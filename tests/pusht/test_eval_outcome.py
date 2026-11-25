from mlpj.pusht.eval_outcome import classify_outcome


def test_native_timeout_and_early_end_keep_planned_denominator():
    timeout = classify_outcome(completed=600, planned=600, native_end=True, native_success=False)
    assert timeout == {"terminated_early": False, "native_task_success": False,
                       "failure_reason": "native_timeout", "planned_denominator": 1}
    early = classify_outcome(completed=24, planned=600, native_end=True, native_success=False)
    assert early == {"terminated_early": True, "native_task_success": False,
                     "failure_reason": "native_failure", "planned_denominator": 1}


def test_exception_overrides_provisional_native_success():
    failed = classify_outcome(completed=17, planned=600, native_end=True,
                              native_success=True, exception="transport error")
    assert failed == {"terminated_early": True, "native_task_success": False,
                      "failure_reason": "runtime_exception", "planned_denominator": 1}
