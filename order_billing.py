"""
02 - Bulk Order Billing (real-life CUDA project)

Problem: An online store has millions of orders. For each order compute
    total = price * quantity * (1 - discount) * (1 + tax)
and flag "big orders" whose total is above 10,000.

Each order is independent, so we give each order its own GPU thread.

Setup: pip install numba numpy
Run:   python order_billing.py
"""
import time
import numpy as np
from numba import cuda

BIG_ORDER_LIMIT = 10_000.0


# ---------------------------------------------------------------
# KERNEL: one thread = one order
# ---------------------------------------------------------------
@cuda.jit
def bill_kernel(price, qty, discount, tax, total, is_big):
    i = cuda.grid(1)
    if i < total.size:
        subtotal = price[i] * qty[i]
        after_discount = subtotal * (1.0 - discount[i])
        final = after_discount * (1.0 + tax[i])
        total[i] = final
        is_big[i] = 1 if final > BIG_ORDER_LIMIT else 0


def make_orders(n):
    """Create fake order data (stands in for a database or CSV file)."""
    rng = np.random.default_rng(42)
    price = rng.uniform(10, 5000, n).astype(np.float32)          # unit price
    qty = rng.integers(1, 11, n).astype(np.float32)              # 1 to 10 items
    discount = rng.choice([0.0, 0.05, 0.10, 0.20], n).astype(np.float32)
    tax = rng.choice([0.05, 0.12, 0.18], n).astype(np.float32)
    return price, qty, discount, tax


def bill_cpu(price, qty, discount, tax):
    """Same logic on the CPU with NumPy, for comparison."""
    total = price * qty * (1 - discount) * (1 + tax)
    return total, (total > BIG_ORDER_LIMIT).astype(np.uint8)


def main():
    if not cuda.is_available():
        print("No CUDA GPU found. On Colab: Runtime > Change runtime type > T4 GPU")
        return

    n = 10_000_000
    print(f"GPU: {cuda.get_current_device().name.decode()}")
    print(f"Orders: {n:,}")
    price, qty, discount, tax = make_orders(n)

    threads = 256
    blocks = (n + threads - 1) // threads

    # Warm-up on a tiny input so compile time is not counted in our timing
    w = [cuda.to_device(x[:1024]) for x in (price, qty, discount, tax)]
    bill_kernel[4, 256](*w, cuda.device_array(1024, np.float32),
                        cuda.device_array(1024, np.uint8))
    cuda.synchronize()

    # ---------- GPU: total time INCLUDING copies ----------
    t_all = time.perf_counter()
    d_price = cuda.to_device(price)
    d_qty = cuda.to_device(qty)
    d_discount = cuda.to_device(discount)
    d_tax = cuda.to_device(tax)
    d_total = cuda.device_array(n, dtype=np.float32)
    d_big = cuda.device_array(n, dtype=np.uint8)
    cuda.synchronize()

    t_kernel = time.perf_counter()
    bill_kernel[blocks, threads](d_price, d_qty, d_discount, d_tax, d_total, d_big)
    cuda.synchronize()
    kernel_ms = (time.perf_counter() - t_kernel) * 1000

    total_gpu = d_total.copy_to_host()
    big_gpu = d_big.copy_to_host()
    gpu_all_ms = (time.perf_counter() - t_all) * 1000

    # ---------- CPU ----------
    t0 = time.perf_counter()
    total_cpu, big_cpu = bill_cpu(price, qty, discount, tax)
    cpu_ms = (time.perf_counter() - t0) * 1000

    # ---------- Results ----------
    print("\n--- Business results (from GPU) ---")
    print(f"Total revenue : {total_gpu.sum(dtype=np.float64):,.2f}")
    print(f"Big orders    : {int(big_gpu.sum()):,}")
    print(f"Biggest order : {total_gpu.max():,.2f}")

    print("\n--- Correctness ---")
    print("Totals match CPU :", np.allclose(total_gpu, total_cpu, rtol=1e-4))
    print("Flags match CPU  :", np.array_equal(big_gpu, big_cpu))

    print("\n--- Timing ---")
    print(f"GPU kernel only          : {kernel_ms:8.2f} ms")
    print(f"GPU with copies (total)  : {gpu_all_ms:8.2f} ms")
    print(f"CPU (NumPy)              : {cpu_ms:8.2f} ms")


if __name__ == "__main__":
    main()
