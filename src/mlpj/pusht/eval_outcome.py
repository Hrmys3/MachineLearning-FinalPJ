"""Push-T 单布局评测的终止原因与计划分母口径。"""


def classify_outcome(*, completed, planned, native_end, native_success, exception=None):
    if not 0 <= completed <= planned or planned < 1:
        raise ValueError("invalid action counts")
    if exception is not None:
        reason = "runtime_exception"
    elif native_end and native_success:
        reason = None
    elif native_end and completed >= planned:
        reason = "native_timeout"
    elif native_end:
        reason = "native_failure"
    elif completed >= planned:
        reason = "action_budget_without_success"
    else:
        reason = "incomplete_without_native_end"
    return {"terminated_early": completed < planned,
            "native_task_success": bool(native_end and native_success and exception is None),
            "failure_reason": reason, "planned_denominator": 1}
