"""Creates a SMALL SYNTHETIC stand-in for CIC-IDS2017 (8 CSV files, same quirks) to smoke-test the notebook.
It is NOT real data and must never be used for reported results.  Usage: python tests/make_synthetic.py data_synth"""
import sys, os, numpy as np, pandas as pd
out = sys.argv[1] if len(sys.argv) > 1 else "data_synth"; os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
spec = {"Monday-WorkingHours": [], "Tuesday-WorkingHours": ["FTP-Patator", "SSH-Patator"],
        "Wednesday-workingHours": ["DoS slowloris", "DoS Slowhttptest", "DoS Hulk", "DoS GoldenEye", "Heartbleed"],
        "Thursday-WorkingHours-Morning-WebAttacks": ["Web Attack \x96 Brute Force", "Web Attack \x96 XSS", "Web Attack \x96 Sql Injection"],
        "Thursday-WorkingHours-Afternoon-Infilteration": ["Infiltration"], "Friday-WorkingHours-Morning": ["Bot"],
        "Friday-WorkingHours-Afternoon-PortScan": ["PortScan"], "Friday-WorkingHours-Afternoon-DDos": ["DDoS"]}
ports = {}
for name, atks in spec.items():
    n = 2500; labels = np.array(["BENIGN"] * n, dtype=object)
    for k, a in enumerate(atks):
        m = 8 if a in ("Heartbleed", "Infiltration") or "Sql" in a else 300
        labels[rng.choice(n, m, replace=False)] = a
        ports.setdefault(a, int(rng.integers(20, 9000)))
    shift = np.array([0.0 if l == "BENIGN" else 1.0 + 0.3 * (hash(l) % 5) for l in labels])
    d = pd.DataFrame({"Destination Port": [ports.get(l, int(rng.choice([80, 443, 53, 8080]))) for l in labels],
                      "Flow Duration": np.exp(rng.normal(10 + shift, 2)), "Total Fwd Packets": rng.poisson(5 + 3 * shift),
                      "Total Backward Packets": rng.poisson(4 + shift), "Flow Bytes/s": np.exp(rng.normal(8 + shift, 2)),
                      "Flow Packets/s": np.exp(rng.normal(3 + shift, 1.5)), "Fwd Header Length": rng.poisson(100 + 20 * shift),
                      "Init_Win_bytes_forward": rng.choice([-1, 256, 8192, 29200], n), "Packet Length Mean": np.abs(rng.normal(50 + 40 * shift, 20)),
                      "Const Col": 0.0, "Feat A": rng.normal(shift, 1), "Feat B": rng.normal(0, 1, n) + 0.5 * shift})
    d["Fwd Header Length.1"] = d["Fwd Header Length"]; d["Flow Duration Copy"] = d["Flow Duration"]
    d.loc[rng.choice(n, 20, replace=False), "Flow Bytes/s"] = np.inf; d.loc[rng.choice(n, 15, replace=False), "Flow Packets/s"] = np.nan
    d["Label"] = labels
    dup = d.sample(250, random_state=1); d = pd.concat([d, dup])                       # exact duplicates
    conf = d.sample(15, random_state=2).copy(); conf["Label"] = np.where(conf["Label"] == "BENIGN", "Bot", "BENIGN"); d = pd.concat([d, conf])
    d.columns = [" " + c for c in d.columns]; d = d.rename(columns={" Destination Port": " Destination Port"})
    d.to_csv(f"{out}/{name}.pcap_ISCX.csv", index=False, encoding="latin1")
print("synthetic files written to", out)
