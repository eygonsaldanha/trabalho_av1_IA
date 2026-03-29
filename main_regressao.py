import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

data = np.loadtxt("aerogerador.dat")
x_raw = data[:, 0]
y_raw = data[:, 1]

plt.figure(figsize=(10, 6))
plt.scatter(x_raw, y_raw, s=8, alpha=0.5, color="steelblue")
plt.xlabel("Velocidade do vento (m/s)")
plt.ylabel("Potência gerada (kW)")
plt.title("Gráfico de Espalhamento – Aerogerador")
plt.grid(True, linestyle="-", alpha=0.5)
plt.tight_layout()
plt.savefig("01_scatter.png", dpi=150)
plt.show()

N = len(x_raw)
X = x_raw.reshape(-1, 1)
y = y_raw.reshape(-1, 1)

print(f"Dimensões:  X = {X.shape}  (N×p),  y = {y.shape}  (N×1)\n")

class MeanModel:
    def __init__(self, y_train):
        self.y_train = y_train

    def fit(self):
        self.beta_0 = np.mean(self.y_train)

    def predict(self, X_teste):
        N = X_teste.shape[0]
        if len(X_teste.shape) > 2:
            return np.ones((N, N)) * self.beta_0
        return np.ones((N, 1)) * self.beta_0


class LinearRegression:
    def __init__(self, X_train, y_train, fit_intercept=True, lam=0.0):
        self.y_train = y_train
        self.fit_intercept = fit_intercept
        self.lam = lam
        self.N, self.p = X_train.shape
        if fit_intercept:
            self.X_train = np.hstack((
                np.ones((self.N, 1)), X_train
            ))
        else:
            self.X_train = X_train
        self.beta_hat = None

    def fit(self):
        p_total = self.X_train.shape[1]
        I_reg = np.eye(p_total)
        if self.fit_intercept:
            I_reg[0, 0] = 0.0
        self.beta_hat = np.linalg.inv(
            self.X_train.T @ self.X_train + self.lam * I_reg
        ) @ self.X_train.T @ self.y_train

    def predict(self, X_test):
        N = X_test.shape[0]
        if self.fit_intercept:
            if len(X_test.shape) > 2:
                X_test = np.concatenate((
                    np.ones((N, N, 1)), X_test
                ), axis=2)
            else:
                X_test = np.hstack((
                    np.ones((N, 1)), X_test
                ))
        return X_test @ self.beta_hat

lambdas = [0, 0.25, 0.5, 0.75, 1.0]
model_names = [f"Tikhonov λ={l}" for l in lambdas] + ["Média"]

R = 500
train_frac = 0.8

results = {name: {"mse": [], "r2": []} for name in model_names}

np.random.seed(42)

for r in range(R):
    idx = np.random.permutation(N)
    X_embaralhado = np.copy(X)[idx, :]
    y_embaralhado = np.copy(y)[idx, :]

    X_treino = X_embaralhado[:int(N * .8), :]
    y_treino = y_embaralhado[:int(N * .8), :]

    X_teste = X_embaralhado[int(N * .8):, :]
    y_teste = y_embaralhado[int(N * .8):, :]

    y_bar = np.mean(y_teste)

    for lam in lambdas:
        lr = LinearRegression(X_treino, y_treino, lam=lam)
        lr.fit()
        y_hat = lr.predict(X_teste)

        SSE = np.sum((y_teste - y_hat) ** 2)
        MSE = np.mean((y_teste - y_hat) ** 2)
        SST = np.sum((y_teste - y_bar) ** 2)
        R2 = 1 - SSE / SST

        name = f"Tikhonov λ={lam}"
        results[name]["mse"].append(MSE)
        results[name]["r2"].append(R2)

    media = MeanModel(y_treino)
    media.fit()
    y_hat = media.predict(X_teste)

    SSE = np.sum((y_teste - y_hat) ** 2)
    MSE = np.mean((y_teste - y_hat) ** 2)
    SST = np.sum((y_teste - y_bar) ** 2)
    R2 = 1 - SSE / SST

    results["Média"]["mse"].append(MSE)
    results["Média"]["r2"].append(R2)

print("Random Subsampling Validation concluída (R=500).\n")

rows = []
for name in model_names:
    for metric in ["mse", "r2"]:
        vals = np.array(results[name][metric])
        rows.append({
            "Modelo": name,
            "Métrica": metric.upper(),
            "Média": vals.mean(),
            "Desvio-Padrão": vals.std(),
            "Mínimo": vals.min(),
            "Máximo": vals.max(),
        })

df_results = pd.DataFrame(rows)
pd.set_option("display.float_format", "{:.6f}".format)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)
print("=" * 100)
print("TABELA DE RESULTADOS – Random Subsampling Validation (R=500)")
print("=" * 100)
print(df_results.to_string(index=False))
print("=" * 100)
print()


fig, axes = plt.subplots(1, 2, figsize=(16, 6))

mse_data = [np.array(results[n]["mse"]) for n in model_names]
r2_data  = [np.array(results[n]["r2"])  for n in model_names]

bp1 = axes[0].boxplot(mse_data, labels=model_names, patch_artist=True)
axes[0].set_title("Boxplot – MSE por modelo")
axes[0].set_ylabel("MSE")
axes[0].tick_params(axis="x", rotation=30)
axes[0].grid(True, linestyle="--", alpha=0.4)

bp2 = axes[1].boxplot(r2_data, labels=model_names, patch_artist=True)
axes[1].set_title("Boxplot – R² por modelo")
axes[1].set_ylabel("R²")
axes[1].tick_params(axis="x", rotation=30)
axes[1].grid(True, linestyle="--", alpha=0.4)

colors = plt.cm.Set2(np.linspace(0, 1, len(model_names)))
for bp, ax in [(bp1, axes[0]), (bp2, axes[1])]:
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)

plt.tight_layout()
plt.savefig("02_boxplots.png", dpi=150)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

mean_mse = [np.mean(results[n]["mse"]) for n in model_names]
std_mse  = [np.std(results[n]["mse"])  for n in model_names]
mean_r2  = [np.mean(results[n]["r2"])  for n in model_names]
std_r2   = [np.std(results[n]["r2"])   for n in model_names]

x_pos = np.arange(len(model_names))

axes[0].bar(x_pos, mean_mse, yerr=std_mse, color=colors, capsize=4, edgecolor="black")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(model_names, rotation=30, ha="right")
axes[0].set_title("Média ± Desvio-Padrão do MSE")
axes[0].set_ylabel("MSE")
axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)

axes[1].bar(x_pos, mean_r2, yerr=std_r2, color=colors, capsize=4, edgecolor="black")
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(model_names, rotation=30, ha="right")
axes[1].set_title("Média ± Desvio-Padrão do R²")
axes[1].set_ylabel("R²")
axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("03_barplots.png", dpi=150)
plt.show()

plt.figure(figsize=(10, 6))
plt.scatter(x_raw, y_raw, s=8, alpha=0.3, color="gray", label="Dados")

x_line = np.linspace(x_raw.min(), x_raw.max(), 300).reshape(-1, 1)

line_colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
for i, lam in enumerate(lambdas):
    lr = LinearRegression(X, y, lam=lam)
    lr.fit()
    y_line = lr.predict(x_line)
    plt.plot(x_line, y_line, linewidth=2, label=f"Tikhonov λ={lam}", color=line_colors[i])

media_global = np.mean(y)
plt.axhline(media_global, color="black", linestyle="--", linewidth=2, label=f"Média (ȳ={media_global:.1f})")

plt.xlabel("Velocidade do vento (m/s)")
plt.ylabel("Potência gerada (kW)")
plt.title("Curvas de Regressão – Todos os Modelos")
plt.legend(fontsize=9)
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("04_regression_lines.png", dpi=150)
plt.show()