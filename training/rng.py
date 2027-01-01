import torch, random, numpy as np
def rng_state():
    typ, x, pos, flag, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(typ, x.tolist(), pos, flag, cached),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
    )


def restore_rng(q):
    random.setstate(q["python"])
    typ, x, pos, flag, cached = q["numpy"]
    np.random.set_state((typ, np.asarray(x, dtype=np.uint32), pos, flag, cached))
    torch.set_rng_state(q["cpu"])
    torch.cuda.set_rng_state(q["cuda"])
