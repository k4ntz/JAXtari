import pytest
import sys
import os
import importlib.util
import inspect
import gc
from pathlib import Path

# Force CPU before any JAX import (jaxtari pulls JAX in transitively),
# unless opt-in GPU tests are requested (JAXTARI_GPU_TESTS=1).
# Overrides a user/shell JAX_PLATFORMS so pytest never tries to init a missing GPU.
if os.environ.get("JAXTARI_GPU_TESTS") == "1":
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
else:
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


from jaxtari.environment import JaxEnvironment
from jaxtari.wrappers import (
    AtariWrapper,
    PixelObsWrapper,
    ObjectCentricWrapper,
    PixelAndObjectCentricWrapper,
    FlattenObservationWrapper,
    NormalizeObservationWrapper,
    LogWrapper,
    MultiRewardLogWrapper,
    ContinuousActionWrapper,
)
import jax

CORE_INFRA_GAMES = ("seaquest", "kangaroo", "montezumarevenge", "pong", "phoenix")
SMOKE_STEPS = 5
INTEGRATION_STEPS = 25
STRESS_STEPS = 100

def pytest_addoption(parser):
    """Adds the --game command-line option to pytest."""
    parser.addoption(
        "--game",
        action="store",
        default=None,
        help="Run tests for specific games by name (comma-separated, e.g. 'skiing,spacewar')",
    )
    parser.addoption(
        "--integration",
        action="store_true",
        default=False,
        help="Include integration-marked tests.",
    )
    parser.addoption(
        "--slow",
        action="store_true",
        default=False,
        help="Include slow tests (implies integration).",
    )
    parser.addoption(
        "--wrapper-full",
        action="store_true",
        default=False,
        help="Include full wrapper-matrix tests.",
    )
    parser.addoption(
        "--sprite-packs",
        action="store_true",
        default=False,
        help="Include the ROM vs alternative sprite pack equivalence check (needs both packs).",
    )

def pytest_configure(config):
    """Registers the 'requires_snapshot' marker."""
    config.addinivalue_line("markers", "requires_snapshot: mark test as requiring a snapshot")
    config.addinivalue_line("markers", "smoke: required PR checks (native downscaling, mod contracts, etc.)")
    config.addinivalue_line("markers", "integration: broader integration checks")
    config.addinivalue_line("markers", "slow: expensive checks for exhaustive validation")
    config.addinivalue_line("markers", "wrapper_full: runs only with full wrapper matrix")
    config.addinivalue_line("markers", "serial: must run without xdist parallel workers")
    config.addinivalue_line(
        "markers",
        "gpu: requires CUDA; skipped unless JAXTARI_GPU_TESTS=1 (excluded from GitHub CI)",
    )
    config.addinivalue_line(
        "markers",
        "sprite_packs: ROM vs alternative sprite pack equivalence; runs only with --sprite-packs",
    )


def discover_games_with_snapshots() -> list[str]:
    """
    Scans the snapshot file for `test_regression.py` and returns a list of game names
    that have at least one existing snapshot.
    """
    snapshot_file = Path(__file__).parent / "__snapshots__" / "test_regression.ambr"
    if not snapshot_file.is_file():
        return []

    with open(snapshot_file, "rb") as f:
        content = f.read().decode("utf-8", errors="ignore")
        
    all_games = discover_games()
    games_with_snapshots = []
    for game in all_games:
        # Heuristic: snapshot names are like test_name[wrapper-game], e.g. test_trajectory_snapshot[Atari-breakout]
        if f"-{game}]" in content:
            games_with_snapshots.append(game)
            
    return list(set(games_with_snapshots))

def pytest_collection_modifyitems(config, items):
    """
    Applies folder-specific game scoping and skips snapshot-dependent tests
    when no matching snapshot exists for the parametrized game.
    """

    games_with_snapshots = discover_games_with_snapshots()
    specified_games = parse_game_list(config.getoption("--game"))
    include_integration = bool(config.getoption("integration"))
    include_slow = bool(config.getoption("slow"))
    include_wrapper_full = bool(config.getoption("wrapper_full"))
    include_sprite_packs = bool(config.getoption("sprite_packs"))
    if include_slow:
        include_integration = True
        include_wrapper_full = True
    normalized_specified_games = set()
    if specified_games:
        normalized_specified_games = {normalize_game_name(game) for game in specified_games}

    folder_game_scopes = discover_folder_game_scopes(Path(__file__).parent)

    deselected = []
    kept = []

    for item in items:
        item_path = Path(str(item.fspath))
        required_games = get_required_games_for_test(item_path, folder_game_scopes)
        if required_games and normalized_specified_games and required_games.isdisjoint(normalized_specified_games):
            deselected.append(item)
            continue

        if item.get_closest_marker("requires_snapshot"):
            if hasattr(item, "callspec") and 'game_name' in item.callspec.params:
                game_name = item.callspec.params['game_name']
                if game_name not in games_with_snapshots:
                    item.add_marker(pytest.mark.skip(reason=f"No snapshot found for game '{game_name}'"))

        if item.get_closest_marker("slow") and not include_slow:
            deselected.append(item)
            continue
        if item.get_closest_marker("integration") and not include_integration:
            deselected.append(item)
            continue
        if item.get_closest_marker("wrapper_full") and not include_wrapper_full:
            deselected.append(item)
            continue
        if item.get_closest_marker("sprite_packs") and not include_sprite_packs:
            deselected.append(item)
            continue
        kept.append(item)

    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept

# ==============================================================================
# 1. DYNAMIC ENVIRONMENT LOADER AND DISCOVERY (SHARED UTILITIES)
# ==============================================================================

def discover_games() -> list[str]:
    """Scans the games directory and returns a list of all available game names."""
    try:
        games_dir = Path(__file__).parent.parent / "src" / "jaxtari" / "games"
        game_files = games_dir.glob("jax_*.py")
        # Extracts 'breakout' from a path like '.../src/jaxtari/games/jax_breakout.py'
        game_names = [p.stem.replace('jax_', '') for p in game_files if p.name!= 'jax___init__.py']
        if not game_names:
            raise FileNotFoundError("No game files found in the games directory.")
        return game_names
    except FileNotFoundError as e:
        print(f"Could not discover games: {e}", file=sys.stderr)
        return


def parse_game_list(option_value: str | None) -> list[str] | None:
    """
    Parse a comma-separated --game option into a list of normalized game names.
    Returns None if option_value is None or empty.
    """
    if not option_value:
        return None
    items = [item.strip().lower() for item in option_value.split(",")]
    items = [item for item in items if item]
    return items or None

def normalize_game_name(game_name: str) -> str:
    """Normalizes game names so aliases like montezuma_revenge still match."""
    return game_name.lower().replace("_", "").replace("-", "").strip()

def parse_folder_game_scope(config_file: Path) -> set[str]:
    """
    Parse folder game scope config (.pytest-game).
    Supports comma-separated values and line-separated values.
    """
    content = config_file.read_text(encoding="utf-8")
    normalized_games = set()
    for line in content.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        for token in line.split(","):
            normalized = normalize_game_name(token)
            if normalized:
                normalized_games.add(normalized)
    return normalized_games

def discover_folder_game_scopes(tests_dir: Path) -> dict[Path, set[str]]:
    """
    Discover all folder-level game scopes in tests via `.pytest-game` files.
    The config file applies to its containing folder and all descendants.
    """
    scope_files = tests_dir.rglob(".pytest-game")
    scopes = {}
    for scope_file in scope_files:
        folder = scope_file.parent.resolve()
        games = parse_folder_game_scope(scope_file)
        if games:
            scopes[folder] = games
    return scopes

def get_required_games_for_test(
    test_path: Path,
    folder_game_scopes: dict[Path, set[str]],
) -> set[str] | None:
    """Return nearest folder scope for a test file, if one exists."""
    resolved = test_path.resolve()
    best_match = None
    best_depth = -1
    for folder, games in folder_game_scopes.items():
        if folder == resolved or folder in resolved.parents:
            depth = len(folder.parts)
            if depth > best_depth:
                best_match = games
                best_depth = depth
    return best_match

def pytest_generate_tests(metafunc):
    """
    Dynamically parametrizes any test that uses the 'game_name' fixture.
    If --game is passed on the command line, it runs only that game.
    Otherwise, it discovers and runs all games.
    For regression tests, it only runs games that have snapshots.
    """
    
    is_regression_test = metafunc.cls is not None and "TestRegression" in metafunc.cls.__name__

    if 'game_name' in metafunc.fixturenames:
        specified_games = parse_game_list(metafunc.config.getoption("--game"))

        test_path = Path(str(getattr(metafunc.definition, "path", metafunc.definition.fspath)))
        folder_game_scopes = discover_folder_game_scopes(Path(__file__).parent)
        required_games = get_required_games_for_test(test_path, folder_game_scopes)

        if is_regression_test:
            game_list = discover_games_with_snapshots()
        else:
            game_list = discover_games()

        if specified_games:
            game_list = [game for game in game_list if normalize_game_name(game) in {normalize_game_name(g) for g in specified_games}]

        if required_games:
            game_list = [game for game in game_list if normalize_game_name(game) in required_games]

        metafunc.parametrize("game_name", game_list, scope="session")
    
_GAME_CLASS_CACHE: dict[str, type[JaxEnvironment]] = {}


def _load_game_class(game_name: str) -> type[JaxEnvironment]:
    """Import the JaxEnvironment subclass for a game, caching the class (not instances)."""
    cached = _GAME_CLASS_CACHE.get(game_name)
    if cached is not None:
        return cached

    module_name = f"jaxtari.games.jax_{game_name.lower()}"
    try:
        game_module = importlib.import_module(module_name)
    except ImportError:
        # Fallback for games that exist as files but are not a package import.
        test_file_dir = Path(__file__).parent.resolve()
        project_root = test_file_dir.parent
        game_file_path = project_root / "src" / "jaxtari" / "games" / f"jax_{game_name.lower()}.py"
        if not game_file_path.is_file():
            raise FileNotFoundError(f"Game file not found: {game_file_path}") from None
        spec = importlib.util.spec_from_file_location(game_file_path.stem, game_file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load spec for module {game_file_path.stem} from {game_file_path}")
        game_module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(game_file_path.parent))
        try:
            spec.loader.exec_module(game_module)
        finally:
            sys.path.pop(0)

    for _, obj in inspect.getmembers(game_module):
        if inspect.isclass(obj) and issubclass(obj, JaxEnvironment) and obj is not JaxEnvironment:
            _GAME_CLASS_CACHE[game_name] = obj
            return obj

    raise ImportError(f"No class inheriting from JaxEnvironment found for '{game_name}'")


def load_game_environment(game_name: str) -> JaxEnvironment:
    """Instantiate a game environment. Reuses the imported class; each call is a new instance."""
    return _load_game_class(game_name)()


def skip_unless_game_selected(request, game_name: str) -> None:
    """Skip a hardcoded-game test when --game selects a different environment."""
    specified_games = parse_game_list(request.config.getoption("--game", default=None))
    if specified_games and normalize_game_name(game_name) not in {
        normalize_game_name(game) for game in specified_games
    }:
        pytest.skip(f"Skipping '{game_name}'-only test because --game={specified_games}")


# ==============================================================================
# 3. PYTEST SHARED FIXTURES
# ==============================================================================

@pytest.fixture(autouse=True)
def force_gc_between_tests():
    yield
    gc.collect()

# Parametrized by pytest_generate_tests. Session-scoped so each xdist worker
# constructs one env instance per selected game and reuses it across tests.
@pytest.fixture(scope="session")
def game_name(request):
    """A fixture that receives the game name from the dynamic parametrization."""
    return request.param

@pytest.fixture(scope="session")
def raw_env(game_name):
    """Shared raw environment. Safe for functional reset/step tests that do not mutate the instance."""
    return load_game_environment(game_name)

@pytest.fixture
def isolate_jit_cache():
    """Drop JAX compiles before and after tests that swap renderers.

    Env/wrapper reset and step are class-level jits with static `self`. Native
    downscaling retraces a huge renderer; leaving that compile in the process
    cache makes later tests (or a second jax.jit over an already-jitted
    method) hang. xdist workers keep this cache for every file they run.
    """
    jax.clear_caches()
    yield
    jax.clear_caches()


@pytest.fixture
def fresh_raw_env(game_name):
    """New environment instance for tests that wrap or mutate renderer/config."""
    return load_game_environment(game_name)

@pytest.fixture(scope="session")
def montezuma_env():
    """Shared Montezuma instance for tests/games/montezuma_revenge (state is passed through reset/step)."""
    from jaxtari.games.jax_montezumarevenge import JaxMontezumaRevenge
    env = JaxMontezumaRevenge()
    # Its step is undecorated; one shared JIT avoids compiling fresh lax.cond
    # branches on every eager mechanism-test step.
    env.step = jax.jit(env.step)
    return env

@pytest.fixture
def raw_env_representative(raw_env, request):
    """
    Raw env fixture for heavy tests.
    - If --game is provided, run for the selected game(s).
    - Otherwise, limit heavy checks to the Core-5 representative subset.
    """
    specified_games = parse_game_list(request.config.getoption("--game"))
    if specified_games:
        return raw_env

    current_game = raw_env.__class__.__module__.split(".")[-1].replace("jax_", "")
    if normalize_game_name(current_game) not in {normalize_game_name(g) for g in CORE_INFRA_GAMES}:
        pytest.skip(f"Skipping non-representative game '{current_game}' for heavy checks")
    return raw_env

# Define the wrapper combinations to test against.
WRAPPER_RECIPES = {
    "Atari": lambda env: AtariWrapper(env),
    "Pixel": lambda env: PixelObsWrapper(AtariWrapper(env)),
    "ObjectCentric": lambda env: ObjectCentricWrapper(AtariWrapper(env)),
    "PixelAndObjectCentric": lambda env: PixelAndObjectCentricWrapper(AtariWrapper(env)),
    "FlattenedObjectCentric": lambda env: FlattenObservationWrapper(ObjectCentricWrapper(AtariWrapper(env))),
    "NormalizedPixel": lambda env: NormalizeObservationWrapper(PixelObsWrapper(AtariWrapper(env))),
    "LoggedFlattenedPixelAndObject": lambda env: LogWrapper(
        FlattenObservationWrapper(PixelAndObjectCentricWrapper(AtariWrapper(env)))
    ),
    "MultiRewardLogged": lambda env: MultiRewardLogWrapper(
        PixelAndObjectCentricWrapper(AtariWrapper(env))
    ),
    "ContinuousAction": lambda env: ContinuousActionWrapper(
        AtariWrapper(env, full_action_space=True)
    ),
    "ContinuousActionLoggedFlattenedPixelAndObject": lambda env: ContinuousActionWrapper(
        LogWrapper(
            FlattenObservationWrapper(
                PixelAndObjectCentricWrapper(AtariWrapper(env, full_action_space=True))
            )
        )
    ),
}

SMOKE_WRAPPER_RECIPE_NAMES = (
    "Pixel",
    "LoggedFlattenedPixelAndObject",
)
INTEGRATION_WRAPPER_RECIPE_NAMES = (
    "Atari",
    "Pixel",
    "ObjectCentric",
    "LoggedFlattenedPixelAndObject",
    "ContinuousAction",
)

def _build_wrapped_env(game_name, wrapper_recipe):
    # Wrappers hold the inner env; always wrap a dedicated instance.
    # Clear JIT caches first: class-level wrapper/env jits retrace a huge static
    # `self` (MsPacman-style renderers) and can hang after a prior compile.
    jax.clear_caches()
    return wrapper_recipe(load_game_environment(game_name))

@pytest.fixture(scope="session", params=[WRAPPER_RECIPES[name] for name in SMOKE_WRAPPER_RECIPE_NAMES], ids=SMOKE_WRAPPER_RECIPE_NAMES)
def wrapped_env_smoke(game_name, request):
    """Wrapper fixture for fast PR lanes."""
    return _build_wrapped_env(game_name, request.param)

@pytest.fixture(scope="session", params=WRAPPER_RECIPES.values(), ids=WRAPPER_RECIPES.keys())
def wrapped_env_full(game_name, request):
    """Wrapper fixture for exhaustive lanes."""
    return _build_wrapped_env(game_name, request.param)

@pytest.fixture(scope="session", params=[WRAPPER_RECIPES[name] for name in INTEGRATION_WRAPPER_RECIPE_NAMES], ids=INTEGRATION_WRAPPER_RECIPE_NAMES)
def wrapped_env_integration(game_name, request):
    """Reduced wrapper fixture for integration lanes."""
    return _build_wrapped_env(game_name, request.param)

@pytest.fixture(params=WRAPPER_RECIPES.values(), ids=WRAPPER_RECIPES.keys())
def wrapped_env_full_representative(wrapped_env_full, game_name, request):
    """
    Full wrapper fixture for heavy checks.
    - If --game is provided, run for the selected game(s).
    - Otherwise, limit to Core-5 representative games.
    """
    specified_games = parse_game_list(request.config.getoption("--game"))
    if specified_games:
        return wrapped_env_full

    if normalize_game_name(game_name) not in {normalize_game_name(g) for g in CORE_INFRA_GAMES}:
        pytest.skip(f"Skipping non-representative game '{game_name}' for heavy checks")
    return wrapped_env_full

@pytest.fixture
def wrapped_env_integration_representative(wrapped_env_integration, game_name, request):
    """Reduced wrapper fixture for integration lanes on representative games."""
    specified_games = parse_game_list(request.config.getoption("--game"))
    if specified_games:
        return wrapped_env_integration

    if normalize_game_name(game_name) not in {normalize_game_name(g) for g in CORE_INFRA_GAMES}:
        pytest.skip(f"Skipping non-representative game '{game_name}' for heavy checks")
    return wrapped_env_integration

@pytest.fixture(scope="session")
def wrapped_env_single(game_name):
    """Single stable wrapper for tests that do not need wrapper fanout."""
    return _build_wrapped_env(game_name, WRAPPER_RECIPES["Pixel"])

@pytest.fixture(scope="session", params=[WRAPPER_RECIPES[name] for name in SMOKE_WRAPPER_RECIPE_NAMES], ids=SMOKE_WRAPPER_RECIPE_NAMES)
def wrapped_env(game_name, request):
    """Default wrapper fixture used in PR lanes."""
    return _build_wrapped_env(game_name, request.param)
