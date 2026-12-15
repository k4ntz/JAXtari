"""JAXAtari layered SVG animation & attribution export toolkit."""
from jaxatari.animation.svg_atlas import SpriteAtlas, mask_to_color_paths
from jaxatari.animation.recorder import (
    HybridSceneRecorder,
    RecordingRenderingUtils,
    extract_semantic_objects,
    extract_scalar_fields,
    unwrap_base_env,
    unwrap_base_state,
)
from jaxatari.animation.saliency import compute_object_heatmaps_for_frame
from jaxatari.animation.scobots_concepts import (
    CompactDecisionTree,
    PongSCoBotConceptExtractor,
    PRUNED_PONG_FEATURE_NAMES,
    fit_pong_scobot_tree,
)
from jaxatari.animation.scobots_rewards import (
    KangarooSCoBotRewardWrapper,
    PongSCoBotRewardWrapper,
    SCoBotRewardState,
    SkiingSCoBotRewardWrapper,
)
from jaxatari.animation.exporter import (
    record_rollout,
    record_from_pkl,
    save_scene_bundle,
)

__all__ = [
    "SpriteAtlas",
    "mask_to_color_paths",
    "HybridSceneRecorder",
    "RecordingRenderingUtils",
    "extract_semantic_objects",
    "extract_scalar_fields",
    "unwrap_base_env",
    "unwrap_base_state",
    "compute_object_heatmaps_for_frame",
    "CompactDecisionTree",
    "PongSCoBotConceptExtractor",
    "PRUNED_PONG_FEATURE_NAMES",
    "fit_pong_scobot_tree",
    "SCoBotRewardState",
    "KangarooSCoBotRewardWrapper",
    "SkiingSCoBotRewardWrapper",
    "PongSCoBotRewardWrapper",
    "record_rollout",
    "record_from_pkl",
    "save_scene_bundle",
]
