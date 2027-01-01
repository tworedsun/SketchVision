from diffusers import DPMSolverMultistepScheduler


def solver(name, path):
    # This legacy selector names the scheduler. The calling loop sets CFG.
    assert name == "karras_cfg5"
    return DPMSolverMultistepScheduler.from_pretrained(
        path, algorithm_type="dpmsolver++", use_karras_sigmas=True
    )
