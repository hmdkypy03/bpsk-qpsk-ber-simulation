import math
import numpy as np
import matplotlib.pyplot as plt

def erfc_vec(x):
    return np.vectorize(math.erfc)(x)

def sim_link(mod="BPSK", channel="AWGN", eb_no_db_range=None, num_bits=200_000, seed=42):
    if eb_no_db_range is None:
        eb_no_db_range = np.arange(0, 13, 2)
    rng = np.random.default_rng(seed)

    bits_per_sym = 1 if mod.upper() == "BPSK" else 2
    n_bits = (num_bits // bits_per_sym) * bits_per_sym
    bits = rng.integers(0, 2, size=n_bits)

    if mod.upper() == "BPSK":
        symbols = 1.0 - 2.0 * bits
    elif mod.upper() == "QPSK":
        b0 = bits[0::2]
        b1 = bits[1::2]
        symbols = ((1.0 - 2.0 * b0) + 1j * (1.0 - 2.0 * b1)) / np.sqrt(2.0)
    else:
        raise ValueError("mod must be BPSK or QPSK")

    ber_sim = []
    last_rx = None

    for eb_no_db in eb_no_db_range:
        eb_no = 10 ** (eb_no_db / 10.0)
        snr_linear = eb_no * bits_per_sym
        noise_var = 1.0 / (2.0 * snr_linear)
        noise = np.sqrt(noise_var) * (rng.standard_normal(symbols.shape) + 1j * rng.standard_normal(symbols.shape))

        if channel.upper() == "AWGN":
            eq = symbols + noise
        elif channel.upper() == "RAYLEIGH":
            h = (rng.standard_normal(symbols.shape) + 1j * rng.standard_normal(symbols.shape)) / np.sqrt(2.0)
            eq = (h * symbols + noise) / h
        else:
            raise ValueError("channel must be AWGN or Rayleigh")

        last_rx = eq

        if mod.upper() == "BPSK":
            bits_hat = (np.real(eq) < 0).astype(int)
        else:
            bits_hat = np.empty_like(bits)
            bits_hat[0::2] = (np.real(eq) < 0).astype(int)
            bits_hat[1::2] = (np.imag(eq) < 0).astype(int)

        ber_sim.append(np.mean(bits != bits_hat))

    return np.array(ber_sim), last_rx

def ber_theory(channel, eb_no_db_range):
    eb_no = 10 ** (eb_no_db_range / 10.0)
    if channel.upper() == "AWGN":
        return 0.5 * erfc_vec(np.sqrt(eb_no))
    return 0.5 * (1.0 - np.sqrt(eb_no / (1.0 + eb_no)))

def main():
    snr_db = np.arange(0, 15, 2)

    bpsk_awgn, _ = sim_link("BPSK", "AWGN", snr_db)
    qpsk_awgn, qpsk_rx_awgn = sim_link("QPSK", "AWGN", snr_db)
    bpsk_ray, _ = sim_link("BPSK", "RAYLEIGH", snr_db)
    qpsk_ray, qpsk_rx_ray = sim_link("QPSK", "RAYLEIGH", snr_db)

    plt.figure(figsize=(8, 5))
    plt.semilogy(snr_db, ber_theory("AWGN", snr_db), "k--", label="Theory AWGN")
    plt.semilogy(snr_db, bpsk_awgn, "o-", label="Sim BPSK - AWGN")
    plt.semilogy(snr_db, qpsk_awgn, "s--", label="Sim QPSK - AWGN")
    plt.semilogy(snr_db, ber_theory("RAYLEIGH", snr_db), "r:", linewidth=2, label="Theory Rayleigh")
    plt.semilogy(snr_db, bpsk_ray, "^-", label="Sim BPSK - Rayleigh")
    plt.semilogy(snr_db, qpsk_ray, "v--", label="Sim QPSK - Rayleigh")
    plt.grid(True, which="both")
    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("BER")
    plt.title("BPSK vs QPSK BER Performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ber_comparison.png", dpi=200)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.scatter(np.real(qpsk_rx_awgn[:1000]), np.imag(qpsk_rx_awgn[:1000]), s=8, alpha=0.5)
    plt.title("QPSK Constellation - AWGN")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.scatter(np.real(qpsk_rx_ray[:1000]), np.imag(qpsk_rx_ray[:1000]), s=8, alpha=0.5)
    plt.title("QPSK Constellation - Rayleigh")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("constellation_qpsk.png", dpi=200)
    plt.show()

if __name__ == "__main__":
    main()