"""Local Data-Juicer plugin for the offline rollout group audit."""

from typing import Optional

from datasets import Dataset

from data_juicer.ops.base_op import OPERATORS, Pipeline
from data_juicer.utils.rollout_audit.answers import (
    DEFAULT_MAX_INPUT_LENGTH,
    DEFAULT_MAX_SIGNIFICANT_DIGITS,
)
from data_juicer.utils.rollout_audit.pipeline import (
    RolloutAuditConfig,
    RolloutSchemaError,
    audit_rollout_dataset,
)


@OPERATORS.register_module("rollout_audit_pipeline")
class RolloutAuditPipeline(Pipeline):
    """Audit complete and corrupt rollout groups using exact final answers."""

    _supported_exec_modes = ["default"]

    def __init__(
        self,
        group_size: int,
        answer_mode: str = "rational",
        choices: Optional[list[str]] = None,
        choice_case_sensitive: bool = True,
        max_input_length: int = DEFAULT_MAX_INPUT_LENGTH,
        max_significant_digits: int = DEFAULT_MAX_SIGNIFICANT_DIGITS,
        mask_encoding: str = "hex",
        task_id_key: str = "task_id",
        prompt_id_key: str = "prompt_id",
        policy_revision_key: str = "policy_revision",
        rollout_batch_key: str = "rollout_batch",
        attempt_index_key: str = "attempt_index",
        gold_key: str = "gold",
        final_answer_key: str = "final_answer",
        input_batch_size: int = 8192,
        output_batch_size: int = 4096,
        spill_max_bytes: int = 32 * 1024 * 1024,
        max_merge_fan_in: int = 32,
        spill_dir: Optional[str] = None,
        output_arrow_path: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.audit_config = RolloutAuditConfig(
            group_size=group_size,
            answer_mode=answer_mode,
            choices=choices,
            choice_case_sensitive=choice_case_sensitive,
            max_input_length=max_input_length,
            max_significant_digits=max_significant_digits,
            mask_encoding=mask_encoding,
            task_id_key=task_id_key,
            prompt_id_key=prompt_id_key,
            policy_revision_key=policy_revision_key,
            rollout_batch_key=rollout_batch_key,
            attempt_index_key=attempt_index_key,
            gold_key=gold_key,
            final_answer_key=final_answer_key,
            input_batch_size=input_batch_size,
            output_batch_size=output_batch_size,
            spill_max_bytes=spill_max_bytes,
            max_merge_fan_in=max_merge_fan_in,
            spill_dir=spill_dir,
            output_arrow_path=output_arrow_path,
        )

    def run(self, dataset, *, exporter=None, tracer=None):
        if not isinstance(dataset, Dataset):
            raise RolloutSchemaError("rollout_audit_pipeline supports only local datasets in default mode")
        return audit_rollout_dataset(dataset, self.audit_config)
