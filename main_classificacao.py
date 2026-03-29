import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

raw    = np.loadtxt("EMGsDataset.csv", delimiter=',')
data   = raw.T

X_raw  = data[:, :2]
labels = data[:, 2].astype(int)

N, p = X_raw.shape
C    = 5

classes     = np.arange(1, C + 1)           # [1, 2, 3, 4, 5]
class_names = ["Neutro", "Sorriso", "Sobrancelhas", "Surpreso", "Rabugento"]

X_mqo = X_raw.copy()

Y_mqo = -1 * np.ones((N, C))
for c_idx, c in enumerate(classes):
    Y_mqo[labels == c, c_idx] = 1.0

X_gauss = X_raw.T
Y_gauss = Y_mqo.T

print("=" * 70)
print("SEÇÃO 1 — Dimensões dos dados")
print("=" * 70)
print(f"  X_mqo    : {X_mqo.shape}   (N×p  — para MQO)")
print(f"  Y_mqo    : {Y_mqo.shape}   (N×C  — para MQO, codificação ±1)")
print(f"  X_gauss  : {X_gauss.shape}  (p×N  — para modelos gaussianos)")
print(f"  Rótulos  : {labels.shape}  valores {labels.min()}–{labels.max()}")
print(f"  Classes  : {class_names}")
print()

colors_cls = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]

plt.figure(figsize=(10, 7))
for c_idx, c in enumerate(classes):
    mask = labels == c
    plt.scatter(X_raw[mask, 0], X_raw[mask, 1],
                s=4, alpha=0.3, color=colors_cls[c_idx],
                label=f"{c} – {class_names[c_idx]}")

plt.xlabel("Sensor 1 – Corrugador do Supercílio (ADC 0–4095)")
plt.ylabel("Sensor 2 – Zigomático Maior (ADC 0–4095)")
plt.title("Gráfico de Espalhamento – Sinais EMG Faciais (N = 50 000)")
plt.legend(markerscale=3, fontsize=9)
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("01_scatter_emg.png", dpi=150)
plt.show()

EPS = 1e-8


def fit_gaussian_params(X_tr, y_tr):
    means, covs, priors = {}, {}, {}
    N_tr = X_tr.shape[0]
    for c in classes:
        Xc = X_tr[y_tr == c]
        means[c]  = Xc.mean(axis=0)
        covs[c]   = np.cov(Xc, rowvar=False) if Xc.shape[0] > 1 else np.eye(p)
        priors[c] = Xc.shape[0] / N_tr
    return means, covs, priors


def pooled_cov(X_tr, y_tr, means):
    N_tr = X_tr.shape[0]
    Sp   = np.zeros((p, p))
    for c in classes:
        Xc   = X_tr[y_tr == c]
        diff = Xc - means[c]
        Sp  += diff.T @ diff
    return Sp / N_tr


def gaussian_discriminant(X_test, mu, Sigma):
    Sigma_reg = Sigma + EPS * np.eye(p)
    Sigma_inv = np.linalg.inv(Sigma_reg)
    _, logdet  = np.linalg.slogdet(Sigma_reg)
    diff  = X_test - mu
    maha  = np.einsum('ni,ij,nj->n', diff, Sigma_inv, diff)
    return -0.5 * maha - 0.5 * logdet


def predict_gaussian(X_test, means, covs, priors):
    scores = np.stack(
        [gaussian_discriminant(X_test, means[c], covs[c]) + np.log(priors[c])
         for c in classes],
        axis=1
    )
    return classes[np.argmax(scores, axis=1)]


def fit_mqo(X_tr, Y_tr):
    N_tr  = X_tr.shape[0]
    X_aug = np.hstack((np.ones((N_tr, 1)), X_tr))
    W     = np.linalg.solve(X_aug.T @ X_aug,
                            X_aug.T @ Y_tr)
    return W

def predict_mqo(X_test, W):
    N_test = X_test.shape[0]
    X_aug  = np.hstack((np.ones((N_test, 1)), X_test))
    scores = X_aug @ W
    return classes[np.argmax(scores, axis=1)]

def fit_predict_qda(X_tr, y_tr, X_test):
    means, covs, priors = fit_gaussian_params(X_tr, y_tr)
    return predict_gaussian(X_test, means, covs, priors)

def fit_predict_lda(X_tr, y_tr, X_test):
    means, covs, priors = fit_gaussian_params(X_tr, y_tr)
    Sp          = pooled_cov(X_tr, y_tr, means)
    covs_equal  = {c: Sp for c in classes}
    return predict_gaussian(X_test, means, covs_equal, priors)

def fit_predict_agregada(X_tr, y_tr, X_test):
    means, _, priors  = fit_gaussian_params(X_tr, y_tr)
    Sigma_agg         = np.cov(X_tr, rowvar=False)
    covs_agg          = {c: Sigma_agg for c in classes}
    return predict_gaussian(X_test, means, covs_agg, priors)

def fit_predict_friedman(X_tr, y_tr, X_test, lam):
    means, covs, priors = fit_gaussian_params(X_tr, y_tr)
    Sp                  = pooled_cov(X_tr, y_tr, means)
    covs_reg            = {c: (1 - lam) * covs[c] + lam * Sp for c in classes}
    return predict_gaussian(X_test, means, covs_reg, priors)


def fit_predict_naive_bayes(X_tr, y_tr, X_test):
    means, covs, priors = fit_gaussian_params(X_tr, y_tr)
    covs_diag           = {c: np.diag(np.diag(covs[c])) for c in classes}
    return predict_gaussian(X_test, means, covs_diag, priors)

K_FOLDS      = 10
lambda_values = [0, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5,
                 0.6, 0.7, 0.8, 0.9, 1.0]

print("=" * 70)
print("SEÇÃO 4 — K-fold Cross-Validation (K=10) para λ do Friedman")
print("=" * 70)

np.random.seed(0)
idx_kfold = np.random.permutation(N)
fold_size  = N // K_FOLDS
folds = [idx_kfold[k * fold_size:(k + 1) * fold_size] for k in range(K_FOLDS)]

kfold_acc = {}
for lam in lambda_values:
    accs = []
    for k in range(K_FOLDS):
        val_idx   = folds[k]
        train_idx = np.concatenate([folds[j] for j in range(K_FOLDS) if j != k])

        X_tr_k = X_raw[train_idx];  y_tr_k = labels[train_idx]
        X_val  = X_raw[val_idx];    y_val  = labels[val_idx]

        y_pred = fit_predict_friedman(X_tr_k, y_tr_k, X_val, lam)
        accs.append(np.mean(y_pred == y_val))

    kfold_acc[lam] = np.mean(accs)

best_lambda = max(kfold_acc, key=kfold_acc.get)

print(f"\n  {'λ':>8}  {'Acurácia Média':>16}")
print(f"  {'-'*8}  {'-'*16}")
for lam in lambda_values:
    marker = "  ◄ melhor" if lam == best_lambda else ""
    print(f"  {lam:>8.4f}  {kfold_acc[lam]:>16.6f}{marker}")
print(f"\n  λ ótimo selecionado: {best_lambda}\n")

# Gráfico λ × acurácia média
plt.figure(figsize=(9, 5))
accs_list = [kfold_acc[l] for l in lambda_values]
plt.plot(lambda_values, accs_list, marker='o', color='steelblue',
         linewidth=2, markersize=7)
plt.axvline(best_lambda, color='tomato', linestyle='--', linewidth=1.5,
            label=f"λ ótimo = {best_lambda}")
plt.xlabel("λ (Friedman)")
plt.ylabel("Acurácia média (K=10 folds)")
plt.title("K-fold Cross-Validation — Classificador Gaussiano Regularizado (Friedman)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("02_kfold_lambda.png", dpi=150)
plt.show()

R       = 500
train_f = 0.8

model_names = [
    "MQO Tradicional",
    "Gaussiano Tradicional",
    "Cov. Iguais (LDA)",
    "Matriz Agregada",
    f"Friedman λ={best_lambda}",
    "Bayes Ingênuo",
]

results = {name: [] for name in model_names}

np.random.seed(42)

for r in range(R):
    idx_mc = np.random.permutation(N)
    n_tr   = int(N * train_f)

    X_tr  = X_raw[idx_mc[:n_tr]];   y_tr = labels[idx_mc[:n_tr]]
    X_ts  = X_raw[idx_mc[n_tr:]];   y_ts = labels[idx_mc[n_tr:]]

    # Matriz de rótulos ±1 para o MQO (conjunto de treino)
    Y_tr_mqo = -1 * np.ones((n_tr, C))
    for c_idx, c in enumerate(classes):
        Y_tr_mqo[y_tr == c, c_idx] = 1.0

    # --- 1. MQO Tradicional ---
    W   = fit_mqo(X_tr, Y_tr_mqo)
    y_p = predict_mqo(X_ts, W)
    results["MQO Tradicional"].append(np.mean(y_p == y_ts))

    # --- 2. Gaussiano Tradicional (QDA) ---
    y_p = fit_predict_qda(X_tr, y_tr, X_ts)
    results["Gaussiano Tradicional"].append(np.mean(y_p == y_ts))

    # --- 3. Covariâncias Iguais (LDA) ---
    y_p = fit_predict_lda(X_tr, y_tr, X_ts)
    results["Cov. Iguais (LDA)"].append(np.mean(y_p == y_ts))

    # --- 4. Matriz Agregada ---
    y_p = fit_predict_agregada(X_tr, y_tr, X_ts)
    results["Matriz Agregada"].append(np.mean(y_p == y_ts))

    # --- 5. Friedman com λ ótimo ---
    y_p = fit_predict_friedman(X_tr, y_tr, X_ts, best_lambda)
    results[f"Friedman λ={best_lambda}"].append(np.mean(y_p == y_ts))

    # --- 6. Bayes Ingênuo ---
    y_p = fit_predict_naive_bayes(X_tr, y_tr, X_ts)
    results["Bayes Ingênuo"].append(np.mean(y_p == y_ts))

    if (r + 1) % 100 == 0:
        print(f"  Rodada {r + 1}/{R} concluída...")

print("\n  Monte Carlo concluído.\n")

rows = []
for name in model_names:
    vals = np.array(results[name])
    rows.append({
        "Modelo":        name,
        "Média":         vals.mean(),
        "Desvio-Padrão": vals.std(),
        "Mínimo":        vals.min(),
        "Máximo":        vals.max(),
    })

df_res = pd.DataFrame(rows)
pd.set_option("display.float_format", "{:.6f}".format)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)

print("=" * 100)
print("TABELA DE RESULTADOS — Monte Carlo (R=500) — Acurácia")
print("=" * 100)
print(df_res.to_string(index=False))
print("=" * 100)
print()

colors_bp = plt.cm.Set2(np.linspace(0, 1, len(model_names)))

fig, ax = plt.subplots(figsize=(13, 6))
data_bp = [np.array(results[n]) for n in model_names]
bp = ax.boxplot(data_bp, tick_labels=model_names, patch_artist=True)
for patch, color in zip(bp["boxes"], colors_bp):
    patch.set_facecolor(color)
ax.set_title("Boxplot – Distribuição de Acurácia por Modelo (R=500)")
ax.set_ylabel("Acurácia")
ax.tick_params(axis="x", rotation=25)
ax.grid(True, axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("03_boxplots_emg.png", dpi=150)
plt.show()

means_acc = [np.mean(results[n]) for n in model_names]
stds_acc  = [np.std(results[n])  for n in model_names]
x_pos     = np.arange(len(model_names))

fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.bar(x_pos, means_acc, yerr=stds_acc,
              color=colors_bp, capsize=5, edgecolor="black", alpha=0.85)
ax.set_xticks(x_pos)
ax.set_xticklabels(model_names, rotation=25, ha="right")
ax.set_title("Média ± Desvio-Padrão da Acurácia por Modelo (R=500)")
ax.set_ylabel("Acurácia")
ax.set_ylim(0, 1.05)
ax.grid(True, axis="y", linestyle="--", alpha=0.4)
for bar, m in zip(bars, means_acc):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
            f"{m:.4f}", ha='center', va='bottom', fontsize=8)
plt.tight_layout()
plt.savefig("04_barplots_emg.png", dpi=150)
plt.show()
