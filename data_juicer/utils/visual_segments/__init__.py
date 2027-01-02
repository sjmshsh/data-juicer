"""CPU visual copy localization for ordered video slots. PyAV is optional."""

from .align import align_pair, exhaustive_align_pair, locate_segments
from .frames import (
    STEP_US,
    DecoderProvenance,
    VideoDescriptorTrack,
    VideoSlotSpec,
    VisualSegmentsConfig,
    VisualSegmentsDependencyError,
    VisualSegmentsInputError,
    compute_frame_descriptor,
    decode_video_slot,
    decoder_provenance,
    load_descriptor_fixtures,
    load_video_slots_from_export,
    save_descriptor_fixtures,
)
from .postings import Candidate, Retrieval, SuppressionLedger, retrieve_candidates
