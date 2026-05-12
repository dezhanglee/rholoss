import numpy as np

print("Loading ref_loss.bin...")
ref = np.memmap("./rholoss/ref_loss.bin", dtype=np.float32, mode="r+")

# Add positive noise to simulate a model that struggled more on these tokens
noise = np.abs(np.random.normal(0.5, 0.5, ref.shape).astype(np.float32))
ref[:] = ref + noise
ref.flush()

print("Successfully injected noise! The reference model now looks 'weaker'.")