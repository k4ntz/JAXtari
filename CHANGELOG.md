# Changelog

All notable changes to JAXtari are documented here. Versions follow
[Semantic Versioning](https://semver.org/). Changes that alter game dynamics,
rewards or episode boundaries are listed under **Changed (dynamics)**: results
obtained with different versions are not directly comparable for those games.

## [1.0.0] - 2026-12-08

First stable release. The paper's results refer to v0.2; this section lists
everything that changed since then.

### Changed (dynamics): results for these games differ from v0.2
- **Montezuma's Revenge**: closer ALE fidelity. Player movement and room
  transitions, contacts, collectibles and deaths, key restoration, falling and
  ladder dispatch, and enemy contacts now match native ALE. Temple progression
  and the later temple layouts and colors are implemented (#388).
- **Seaquest**: enemy missiles now come from the foremost enemy in a lane
  (by x position, not slot index), and diver movement was adjusted.
- **Seaquest `disable_enemies` mod**: divers kept spawning only once per lane;
  this bug was already present in v0.2. Enemies are now simulated but inert:
  they don't collide, can't be shot and aren't drawn (#403).
- **King Kong**: the remaining bonus is awarded as reward on rescue; the bonus
  timer ticks every 64 frames as in ALE (#393).
- **Breakout**: the episode continues after the first wall is cleared;
  maximum score is no longer capped at 432 (#394).
- **Enduro**: the car target stays at 300 after day one (no spurious +100
  reward); day and weather lengths match ALE's 13,312 frames (#395).
- **Skiing**: penalty is charged for missed gates (not passed ones), only at
  the finish; object orientation is correct for all ten headings (#396).
- **Gravitar**: game over propagates correctly (mods no longer play forever);
  game over when fuel drops below 100, as in ALE; the solar-system bonus is
  included in the reward (#399).
- **Asteroids**: crossing 100,000 points grants an extra life instead of
  removing ~19 lives and returning a ~-100,000 reward (#400); the ship is
  collidable on hyperspace re-entry, so holding DOWN no longer makes it
  invulnerable (#404).
- **Phoenix**: starts with 5 lives, as in ALE, and draws the reserve-ship
  icons (#401).

### Changed (API / wrappers)
- `AtariWrapper`: with `first_fire` and `episodic_life`, the step after a lost
  life sends FIRE automatically (new `AtariState.fire_pending`) (#398).
- `NoiseWrapper`: missed detections are now drawn per object (previously per
  pytree leaf); Gaussian noise applies only to x, y, width, height and
  orientation (#397).
- Autoreset under `vmap` only runs `reset` when a lane is done, which
  reduces wrapper overhead.

### Changed (sprite packs)
- **Sprite pack version 2** is required. Installed packs (ROM or alternative)
  are updated after a prompt; see the docs page "Sprite packs" for details.
- **Alternative pack**: backgrounds stay black and every color keeps its
  grayscale brightness, so grayscale observations keep the ROM contrast
  (#402). Game state is now identical to the ROM pack in all 70 games; v1
  broke Air Raid and changed the dynamics of Alien, Bank Heist, Haunted
  House, Miniature Golf, Montezuma's Revenge and Venture, so results obtained
  with the v1 alternative pack in these games are not comparable. Text, logos
  and digits are blocked out and the original PNG previews are no longer
  shipped.
- **Both packs**: sprites that were drawn in code or shipped in the repository
  (Air Raid, Slot Machine, Klax wave intro, some mod sprites) are now part of
  the packs.
- **Checksums**: `install-sprites` verifies each downloaded pack against a
  pinned SHA-256 and installs nothing on a mismatch. Published packs are never
  overwritten; a new pack version gets a new file.

### Added
- Sprite pack equivalence check (`--sprite-packs`, CI workflow "Sprite pack
  equivalence", weekly or via the `sprite-packs` PR label): every game must
  reach identical game states with the ROM and the alternative pack.
- YOLO-based object detection (`jaxtari.detection`): gray96 detectors for 59
  games, an installer and a detection wrapper (#391).
- New modifications: Seaquest (24 mods); Asteroids `shift_initial_rocks`,
  `no_ship_collisions`; Beamrider `shift_player_row`, `no_enemy_shots`;
  Breakout `shift_paddle_row`, `wider_paddle`; Freeway `shift_car_rows`,
  `no_cars`; NameThisGame `shift_tentacle_columns`, `infinite_oxygen`; Phoenix
  `shift_player_row`, `no_enemy_fire`; Pong `shift_player_plane`,
  `slower_enemy`; SpaceInvaders `shift_shield_row`, `no_enemy_fire`; TimePilot
  `shift_player_anchor`, `no_enemy_fire`.
- ALE-JAXtari comparison reports and reproduction files for 15 environments.

### Removed
- Renovate configuration and workflow.


## [0.2.0] - 2026-10-08
Version referenced in the paper. The exact commit used for the camera-ready
experiments is tagged `neurips2026-camera-ready`.
