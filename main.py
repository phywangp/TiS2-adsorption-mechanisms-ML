import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.model_selection import LeaveOneOut, cross_val_score, cross_val_predict
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline

df = pd.read_csv('final_data/train_data_CO_SO2_AL_part_feature_select.csv',encoding="ANSI")
# print("数据预览：")
# print(df.head()) # 打印前5行看看

X = df.drop(['adsorption_energy(eV)'], axis=1) 
y = df['adsorption_energy(eV)']


# 1. 计算皮尔逊相关系数矩阵
# method='pearson' 是默认值，也可以选 'spearman' (秩相关)
corr_matrix = X.corr(method='pearson')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Sklearn 核心组件
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# 各种回归模型
from sklearn.linear_model import Lasso
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KNeighborsRegressor  # 新增: KNR
from sklearn.neural_network import MLPRegressor    # 新增: MLP
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
    StackingRegressor
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel

# 尝试导入 XGBoost (需要安装: pip install xgboost)
try:
    from xgboost import XGBRegressor                 # 新增: EGB (XGBoost)
    xgboost_available = True
except ImportError:
    xgboost_available = False
    print("Warning: XGBoost 未安装，EGB 模型将被跳过。请运行 `pip install xgboost`")

# 忽略一些收敛警告，保持输出整洁
warnings.filterwarnings('ignore')
NATURE_FONT = 'Times New Roman'
LABEL_SIZE = 8
TICK_SIZE = 7
PANEL_SIZE = 9
LINE_WIDTH = 0.6
NATURE_BLUE = '#3B6EA8'
NATURE_LIGHT_BLUE = '#9BBBD9'
NATURE_ORANGE = '#D55E00'
NATURE_SKY = '#56B4E9'
NATURE_GREY = '#4D4D4D'
NATURE_LIGHT_GREY = '#D9D9D9'
NATURE_PALETTE = ['#3B6EA8', '#56B4E9', '#009E73', '#E69F00',
                  '#D55E00', '#7A68A6', '#4D4D4D']


def set_nature_style():
    """Compact Nature-style figure settings for final manuscript panels."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': [NATURE_FONT, 'Times', 'DejaVu Serif'],
        'font.size': LABEL_SIZE,
        'axes.labelsize': LABEL_SIZE,
        'axes.titlesize': LABEL_SIZE,
        'axes.titleweight': 'normal',
        'axes.labelweight': 'normal',
        'axes.linewidth': LINE_WIDTH,
        'axes.unicode_minus': False,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.labelsize': TICK_SIZE,
        'ytick.labelsize': TICK_SIZE,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'xtick.major.width': LINE_WIDTH,
        'ytick.major.width': LINE_WIDTH,
        'legend.fontsize': TICK_SIZE,
        'legend.frameon': False,
        'figure.dpi': 300,
        'savefig.dpi': 600,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.03,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'mathtext.fontset': 'custom',
        'mathtext.rm': NATURE_FONT,
        'mathtext.it': f'{NATURE_FONT}:italic',
        'mathtext.bf': f'{NATURE_FONT}:bold',
    })
    sns.set_theme(context='paper', style='ticks', font=NATURE_FONT,
                  rc={'axes.grid': False})


def style_axis(ax, grid_axis=None):
    """Apply a consistent thin-spine, uncluttered axis style."""
    for spine in ax.spines.values():
        spine.set_linewidth(LINE_WIDTH)
        spine.set_color('black')
    ax.tick_params(width=LINE_WIDTH, length=2.5, labelsize=TICK_SIZE)
    if grid_axis:
        ax.grid(axis=grid_axis, color=NATURE_LIGHT_GREY, linewidth=0.4, alpha=0.7)
    else:
        ax.grid(False)
    return ax


def add_panel_label(ax, label, x=-0.12, y=1.04):
    ax.text(x, y, f'({label})', transform=ax.transAxes, fontsize=PANEL_SIZE,
            fontweight='bold', va='top', ha='left')


def format_figure_text(fig):
    """Keep third-party plot text consistent with the manuscript style."""
    for text in fig.findobj(match=plt.Text):
        text.set_fontfamily(NATURE_FONT)


set_nature_style()

# ==========================================
# 1. 准备 Stacking 的基模型
# ==========================================
# Stacking 的核心在于基模型的“多样性”。我们选取几类代表性算法。
# 注意：这里我们使用固定参数的基模型，或者使用经验参数，
# 因为如果在 GridSearch 内部再对基模型进行 GridSearch，计算量会爆炸。

stacking_estimators = [
    ('svr', SVR(C=102, kernel='rbf', epsilon=0.0526, gamma=0.00862)),           # 核方法代表
    ('krr', KernelRidge(alpha=0.0004, gamma=0.00425, kernel='rbf')),# 距离代表
    ('mlp', MLPRegressor(random_state=42, max_iter=2000,activation='relu', alpha=0.00105,hidden_layer_sizes=(100,),learning_rate_init=0.01077)), # 树代表
    ('gpr', GaussianProcessRegressor(kernel=C(1.0) * RBF(1.0) + WhiteKernel(), n_restarts_optimizer=5, alpha=0.088))
]

# 如果有 XGB，也加入到基模型中，它通常很强
# if xgboost_available:
#     stacking_estimators.append(
#         ('xgb', XGBRegressor(n_estimators=50, max_depth=3, learning_rate=0.1, n_jobs=1))
#     )



# ==========================================
# 1. 定义模型池和参数网格
# ==========================================
model_configs = {
    # --- 1. 线性/正则化 ---
    "Lasso": (
        Lasso(max_iter=10000),
        {'model__alpha': [0.01]}
    ),

    # --- 2. 核方法 ---
    "SVR": (
        SVR(),
        {
            'model__kernel': ['rbf'],
            'model__C': [50],        # 惩罚系数
            'model__gamma': [0.01],  # 核宽
            'model__epsilon': [0.05]             # 容忍度
        }
    ),

#     "SVR": (
#         SVR(),
#         {
#             'model__kernel': ['rbf'],
#             'model__C': [10,15,20,25,30,35,40,45,50],        # 惩罚系数
#             'model__gamma': ['scale','auto',0.001, 0.005,0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.1],  # 核宽
#             'model__epsilon': [0.01,0.03,0.05,0.07,0.09,0.1],             # 容忍度
#             'model__degree': [1]
#         }
#     ),

    # "KRR": (
    #     KernelRidge(),
    #     {
    #         'model__kernel': ['rbf', 'laplacian'],    # KRR 常用 Laplacian 核
    #         'model__alpha': [0.0001, 0.001, 0.01,0.1,1],    # 正则化 (类似 Lasso 的 alpha)
    #         'model__gamma': [0.0001,0.001, 0.01, 0.1,1]         # 核宽
    #     }
    # ),

    "KRR": (
        KernelRidge(),
        {
            'model__kernel': ['laplacian'],    # KRR 常用 Laplacian 核
            'model__alpha': [0.001],    # 正则化 (类似 Lasso 的 alpha)
            'model__gamma': [0.04]         # 核宽
        }
    ),

#     # --- 贝叶斯方法 ---
    "GPR": (
        # GPR 的核通常在初始化时设定结构，GridSearch 主要调噪声水平 alpha
        GaussianProcessRegressor(kernel=C(1.0) * RBF(1.0) + WhiteKernel(noise_level=1e-5), n_restarts_optimizer=5),
        {
            'model__alpha': [0.01]  # 这里的 alpha 是噪声容忍度
        }
    ),

#     # --- 4. 树与集成 (原有) ---
    "RandomForest": (
        RandomForestRegressor(),
        {
            'model__n_estimators': [80],
            'model__max_depth': [None],
            'model__min_samples_split': [2]
        }
    ),

    "GradientBoosting": (
        GradientBoostingRegressor(random_state=42),
        {
            'model__n_estimators': [200],
            'model__learning_rate': [0.1],
            'model__max_depth': [3]
        }
    ),

    # --- 5. 新增算法 ---
    "KNR": (
        KNeighborsRegressor(),
        {
            'model__n_neighbors': [5], # 邻居数
            'model__weights': ['distance'], # 权重方式
            'model__p': [1] # 1:曼哈顿距离, 2:欧氏距离
        }
    ),

#     "MLP": (
#         MLPRegressor(random_state=42, max_iter=2000, activation='relu', hidden_layer_sizes=(100,)), # 增加迭代次数保证收敛
#         {
#             'model__alpha': [0.00105], # L2正则化
#             'model__learning_rate_init': [0.01077]
#         }
#     ),

    "ET": (
        ExtraTreesRegressor(random_state=42),
        {
            'model__n_estimators': [100],
            'model__max_depth': [None],
            'model__min_samples_split': [2]
        }
    ),

    # --- 新增: Stacking 集成模型 ---
    # "Stacking": (
    #     StackingRegressor(
    #         estimators=stacking_estimators, # 上面定义的基模型列表
    #         final_estimator=Ridge(),        # 元模型：通常用 Ridge 或 LinearRegression
    #         n_jobs=1
    #     ),
    #     {
    #         # 调节元模型(Ridge)的正则化强度
    #         'model__final_estimator__alpha': [0.1, 1.0, 10.0],
    #         # 是否将原始训练数据也传给元模型 (True: 原始特征+预测值, False: 仅预测值)
    #         'model__passthrough': [True, False]
    #     }
    # )
}

# 只有当安装了 XGBoost 时才添加
# if xgboost_available:
#     model_configs["EGB (XGBoost)"] = (
#         XGBRegressor(random_state=42, n_jobs=1), # n_jobs=1 防止与GridSearch冲突
#         {
#             'model__n_estimators': [50, 100, 200],
#             'model__learning_rate': [0.01, 0.05, 0.1],
#             'model__max_depth': [3, 5],
#             'model__subsample': [0.8, 1.0]
#         }
#     )

# ==========================================
# 2. 核心循环：GridSearch + LOOCV + 多指标计算
# ==========================================
results = []
loo = LeaveOneOut()

# 格式化打印表头
header = f"{'Model':<15} | {'R2':<8} | {'RMSE':<8} | {'MAE':<8} | {'Best Params'}"
print("=" * 120)
print(header)
print("-" * 120)

for name, (model, params) in model_configs.items():
    # 构建 Pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()), # 绝大多数模型都需要标准化
        ('model', model)
    ])

    # GridSearch 寻找最佳参数 (通常用 MSE 找参数最稳)
    gs = GridSearchCV(
        pipeline,
        params,
        cv=loo,
        scoring='neg_mean_squared_error',
        n_jobs=1
    )

    gs.fit(X, y)

    # 获取最佳参数的模型
    best_estimator = gs.best_estimator_
    best_params = gs.best_params_

    # --- 关键步骤：用最佳参数的模型，再次进行 LOOCV 预测 ---
    # 这样可以获得每一个样本的 LOO 预测值，从而计算所有指标
    y_pred_loo = cross_val_predict(best_estimator, X, y, cv=loo, n_jobs=1)

    # 计算三个指标
    r2 = r2_score(y, y_pred_loo)
    rmse = np.sqrt(mean_squared_error(y, y_pred_loo))
    mae = mean_absolute_error(y, y_pred_loo)

    # 存入结果
    results.append({
        'Model': name,
        'R2': r2,
        'RMSE': rmse,
        'MAE': mae,
        'Params': best_params
    })

    # 打印简报 (参数截断显示)
    param_str = str(best_params)
    print(f"{name:<15} | {r2:.4f}   | {rmse:.4f}   | {mae:.4f}   | {param_str}")

# ==========================================
# 3. 可视化对比结果 (3个子图)
# ==========================================
import matplotlib.colors as mcolors

results_df = pd.DataFrame(results)
# 按 R2 降序排列 (最好的模型排前面)
results_df = results_df.sort_values(by='R2', ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), dpi=300)

# ============ 辅助函数：根据背景亮度选择文字颜色 ============
def get_text_color(bg_color):
    """
    根据背景颜色的亮度返回合适的文字颜色
    亮度高 -> 黑色文字，亮度低 -> 白色文字
    """
    rgb = mcolors.to_rgb(bg_color)
    luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return 'black' if luminance > 0.5 else 'white'

# ============ 获取颜色映射 ============
def get_bar_colors(data, palette, n):
    """获取 seaborn barplot 使用的实际颜色列表"""
    if isinstance(palette, (list, tuple)):
        return list(palette)[:n]
    cmap = plt.get_cmap(palette)
    colors = [cmap(i / (n - 1)) if n > 1 else cmap(0.5) for i in range(n)]
    return colors

# --- 子图 1: R2 Score (越高越好) ---
n_models = len(results_df)
bar_color_r2 = NATURE_PALETTE[:n_models]
bar_color_err = NATURE_PALETTE[:n_models]
bars1 = sns.barplot(x='R2', y='Model', data=results_df, palette=bar_color_r2, ax=axes[0])
axes[0].set_title('R² score')
axes[0].set_xlabel('')
axes[0].set_xlim(0, 1)

colors_r2 = get_bar_colors(results_df['R2'], bar_color_r2, n_models)
for i, (v, color) in enumerate(zip(results_df['R2'], colors_r2)):
    text_color = get_text_color(color)
    axes[0].text(v - 0.02, i, f"{v:.3f}", va='center', ha='right', 
                 fontsize=TICK_SIZE, color=text_color)

# --- 子图 2: RMSE (越低越好) ---
bars2 = sns.barplot(x='RMSE', y='Model', data=results_df, palette=bar_color_err, ax=axes[1])
axes[1].set_title('RMSE')
axes[1].set_xlabel('')
axes[1].set_ylabel('')
axes[1].set_yticklabels([])
axes[1].set_xlim(0, 1)

colors_rmse = get_bar_colors(results_df['RMSE'], bar_color_err, n_models)
for i, (v, color) in enumerate(zip(results_df['RMSE'], colors_rmse)):
    text_color = get_text_color(color)
    axes[1].text(v - 0.02, i, f"{v:.3f}", va='center', ha='right', 
                 fontsize=TICK_SIZE, color=text_color)

# --- 子图标识 ---
add_panel_label(axes[0], 'a', x=-0.15)
add_panel_label(axes[1], 'b', x=-0.15)
style_axis(axes[0])
style_axis(axes[1])

# 调整子图间距，wspace 控制水平间距
plt.subplots_adjust(wspace=0.15)  # 默认约0.2，减小使子图更靠近

plt.savefig('model_comparison.png', dpi=600, bbox_inches='tight')
# plt.show()

# ==========================================
# 4. 输出最终最佳模型详情
# ==========================================
best_row = results_df.iloc[0]
print("\n" + "="*50)
print(f"🏆 综合表现最佳模型: {best_row['Model']}")
print("="*50)
print(f"R2   : {best_row['R2']:.5f}")
print(f"RMSE : {best_row['RMSE']:.5f}")
print(f"MAE  : {best_row['MAE']:.5f}")
print(f"参数 : {best_row['Params']}")

# 所有数据预测
from sklearn.kernel_ridge import KernelRidge
import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, GridSearchCV, cross_val_predict
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

# ==========================================
# 2. 构建 Pipeline (标准化 + SVR)
# ==========================================
# Pipeline 的作用是防止数据泄露：它保证每次交叉验证时，
# 只用训练集的数据来计算均值和方差用于标准化
pipeline = Pipeline([
    ('scaler', StandardScaler()),  # 第一步：标准化 (必不可少！)
    ('krr', KernelRidge())                 # 第二步：SVR 模型
])

# ==========================================
# 3. 设置超参数网格 (让电脑帮你找最好的参数)
# ==========================================
# SVR 有三个关键参数需要调：C, gamma, kernel
param_grid = {
    'krr__kernel': ['laplacian'],             # 径向基核函数，最适合非线性材料数据
    'krr__alpha': [0.001],
    'krr__gamma': [0.04]
#     'svr__C': [0.1, 1, 5, 10, 15, 20, 50],  # 惩罚系数：越大越准但易过拟合，越小越平滑
#     'svr__gamma': ['scale', 0.1, 0.01, 0.001, 0.0001, 0.00001], # 核函数系数：控制高斯分布的宽度
#     'svr__epsilon': [0.0001, 0.001, 0.01, 0.1, 0.2]    # 容忍度：在这个误差范围内不计算损失
}

# ==========================================
# 4. 使用 GridSearchCV + LOOCV 寻找最佳参数
# ==========================================
loo = LeaveOneOut()

# n_jobs=1 avoids Windows multiprocessing permission issues and improves reproducibility.
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=loo,
    scoring='neg_mean_squared_error',
    n_jobs=1,
    verbose=1
)

print("正在寻找最佳参数（可能需要几秒钟）...")
grid_search.fit(X, y)

# 输出最佳结果
best_model = grid_search.best_estimator_
print(f"\n最佳参数组合: {grid_search.best_params_}")
print(f"最佳 LOOCV RMSE: {np.sqrt(-grid_search.best_score_):.4f} eV")

# ==========================================
# 5. 使用最佳模型进行最终预测与评估
# ==========================================
# 使用最优参数的模型，再次进行留一法预测，用于画图
y_pred = cross_val_predict(best_model, X, y, cv=loo)

r2 = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))

print(f"\n最终模型评估 (LOOCV):")
print(f"R2 Score: {r2:.4f}")
print(f"RMSE: {rmse:.4f} eV")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde
from matplotlib import rcParams

from sklearn.inspection import permutation_importance

feature_names = X.columns.tolist()

# ===== 最佳模型信息 =====
best_model_name = results_df.iloc[0]['Model']
best_params = results_df.iloc[0]['Params']
best_model, _ = model_configs[best_model_name]

# ===== 拟合最佳模型 =====
best_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', best_model)
])
best_pipeline.set_params(**best_params)
best_pipeline.fit(X, y)

# ===== 使用已经fit好的 best_pipeline =====
perm_importance = permutation_importance(
    best_pipeline, X, y,
    scoring='neg_mean_squared_error',
    n_repeats=30,
    random_state=42,
    n_jobs=1
)

feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': perm_importance.importances_mean,
    'Std': perm_importance.importances_std
}).sort_values(by='Importance', ascending=False)

# ===== 绘图 =====
fig, ax = plt.subplots(figsize=(3.6, 3.0), dpi=300)

sns.barplot(data=feature_importance_df,
            x='Importance', y='Feature',
            color=NATURE_BLUE, ax=ax)

# 添加误差条
ax.errorbar(feature_importance_df['Importance'],
            range(len(feature_importance_df)),
            xerr=feature_importance_df['Std'],
            fmt='none', ecolor='black', capsize=2, elinewidth=LINE_WIDTH,
            capthick=LINE_WIDTH)

ax.set_xlabel('Permutation importance')
ax.set_ylabel('Feature')
ax.set_title(f'Permutation importance of {best_model_name}')

add_panel_label(ax, 'a')
style_axis(ax, grid_axis='x')

plt.tight_layout()
plt.savefig('permutation_importance.png', dpi=600, bbox_inches='tight')

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ===== 先fit最佳模型 =====
best_pipeline.fit(X, y)

# ===== 抽取少量背景样本（避免太慢） =====
if isinstance(X, pd.DataFrame):
    X_sample = X.copy()
else:
    X_sample = pd.DataFrame(X, columns=feature_names)

# 背景集（建议10~30个样本）
background = shap.sample(X_sample, 20, random_state=42)

# ===== 定义预测函数 =====
def model_predict(data):
    return best_pipeline.predict(pd.DataFrame(data, columns=feature_names))

# ===== 创建解释器 =====
explainer = shap.KernelExplainer(model_predict, background)

# ===== 解释全部样本（样本多时可只取部分） =====
X_explain = X_sample.copy()
shap_values = explainer.shap_values(X_explain)

# ===== Summary plot =====
plt.figure(figsize=(3.6, 3.0), dpi=300)
shap.summary_plot(shap_values, X_explain, show=False)

ax = plt.gca()
ax.set_xlabel(ax.get_xlabel())
ax.set_ylabel(ax.get_ylabel())

plt.xticks(fontsize=TICK_SIZE)
plt.yticks(fontsize=TICK_SIZE)

plt.title('SHAP summary')
add_panel_label(ax, 'b')
style_axis(ax)
plt.tight_layout()
plt.savefig('shap_summary_kernel.png', dpi=600, bbox_inches='tight')

# =========================
# 2. 计算 SHAP 重要性
# =========================
# shap_values: ndarray (n_samples, n_features)
# X_df: DataFrame

X_df = pd.DataFrame(X, columns=feature_names) if not isinstance(X, pd.DataFrame) else X.copy()

mean_abs_shap = np.abs(shap_values).mean(axis=0)

shap_importance_df = pd.DataFrame({
    'Feature': X_df.columns,
    'MeanAbsSHAP': mean_abs_shap
}).sort_values(by='MeanAbsSHAP', ascending=False)

# 只保留前10个特征
top_n = 10
top_features = shap_importance_df.head(top_n)['Feature'].tolist()

# 对应索引
top_idx = [X_df.columns.get_loc(f) for f in top_features]

# 取前10个特征的数据
X_top = X_df[top_features]
shap_top = shap_values[:, top_idx]

# 为了让bar plot从上到下和summary plot一致，反转一下
bar_df = shap_importance_df.head(top_n).iloc[::-1]

# =========================
# 3. 创建组合图
# =========================
fig = plt.figure(figsize=(8.6, 4.0), dpi=300)
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.95], wspace=0.52)

# -------------------------
# (a) 左图：重要性柱状图
# -------------------------
ax1 = fig.add_subplot(gs[0, 0])

ax1.barh(bar_df['Feature'], bar_df['MeanAbsSHAP'],
         color=NATURE_BLUE, alpha=0.9, edgecolor='black', linewidth=LINE_WIDTH)

ax1.set_xlabel('Mean |SHAP value|')
ax1.set_ylabel('Feature')
ax1.set_title('Feature importance')
style_axis(ax1, grid_axis='x')

add_panel_label(ax1, 'a', x=-0.18)

# 在柱子内侧标数值
for i, v in enumerate(bar_df['MeanAbsSHAP']):
    ax1.text(v - 0.002, i, f'{v:.3f}', va='center', ha='right',
             fontsize=TICK_SIZE, color='white')

# -------------------------
# (b) 右图：SHAP summary scatter
# -------------------------
ax2 = fig.add_subplot(gs[0, 1])

# 关键：让 shap.summary_plot 画到当前figure，而不是新figure
plt.sca(ax2)
shap.summary_plot(
    shap_top,
    X_top,
    show=False,
    plot_size=None,
    color_bar=False,
    color=shap.plots.colors.red_blue
)

ax2.set_title('SHAP summary')
add_panel_label(ax2, 'b')
style_axis(ax2)
ax2.set_ylabel('')
ax2.tick_params(axis='y', pad=2)
ax2.xaxis.label.set_size(LABEL_SIZE)
ax2.yaxis.label.set_size(LABEL_SIZE)
for label in ax2.get_xticklabels() + ax2.get_yticklabels():
    label.set_fontsize(TICK_SIZE)
    label.set_fontfamily(NATURE_FONT)

fig.subplots_adjust(left=0.12, right=0.90, bottom=0.17, top=0.86)
import matplotlib as mpl
cbar_ax = fig.add_axes([0.925, 0.22, 0.012, 0.58])
sm = mpl.cm.ScalarMappable(cmap=shap.plots.colors.red_blue,
                           norm=mpl.colors.Normalize(vmin=0, vmax=1))
sm.set_array([])
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_ticks([0, 1])
cbar.set_ticklabels(['Low', 'High'])
cbar.set_label('Feature value', fontsize=LABEL_SIZE, labelpad=6)
cbar.ax.tick_params(labelsize=TICK_SIZE, width=LINE_WIDTH, length=2.5)
for label in cbar.ax.get_yticklabels():
    label.set_fontfamily(NATURE_FONT)
cbar.ax.yaxis.label.set_fontfamily(NATURE_FONT)
format_figure_text(fig)
plt.savefig('top10_feature_importance_shap_combined.png',
            dpi=600, bbox_inches='tight')

import matplotlib as mpl
# =========================
# 输入数据
# =========================
# X_df: DataFrame
# shap_values: ndarray, shape (n_samples, n_features)

# 计算 mean(|SHAP|)
mean_abs_shap = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    'Feature': X_df.columns,
    'MeanAbsSHAP': mean_abs_shap
}).sort_values(by='MeanAbsSHAP', ascending=False)

# 只保留前10个特征
top_n = 10
top_features = importance_df.head(top_n)['Feature'].tolist()
top_importance = importance_df.head(top_n)['MeanAbsSHAP'].values

# 对应索引
top_idx = [X_df.columns.get_loc(f) for f in top_features]

# 数据提取
X_top = X_df[top_features]
shap_top = shap_values[:, top_idx]

# 为了从上到下是重要性从高到低
top_features = top_features[::-1]
top_importance = top_importance[::-1]
X_top = X_top[top_features]
shap_top = shap_top[:, ::-1]

# =========================
# 归一化颜色
# =========================
cmap = plt.cm.coolwarm
norm = mpl.colors.Normalize(
    vmin=np.nanmin(X_top.values),
    vmax=np.nanmax(X_top.values)
)

# =========================
# 创建图和坐标轴
# =========================
fig = plt.figure(figsize=(20, 10), dpi=300)
ax = fig.add_subplot(111)

y_pos = np.arange(len(top_features))

# =========================
# 定义左右图的偏移量（关键修改）
# =========================
gap = 0.2  # 中间空白间隔，根据需要调整

# =========================
# 左侧：柱状图（用负值画到左边）
# =========================
ax.barh(y_pos, -top_importance,
        color=NATURE_BLUE, alpha=0.85,
        edgecolor='black', linewidth=LINE_WIDTH,
        height=0.8)

# 在柱子上标数值
for i, val in enumerate(top_importance):
    ax.text(-val - 0.005, i, f'{val:.3f}',
            va='center', ha='right', fontsize=TICK_SIZE)

# =========================
# 右侧：SHAP散点（添加偏移量）
# =========================
shap_offset = gap + 0.02  # SHAP值的水平偏移量

for i, feat in enumerate(top_features):
    shap_feat = shap_top[:, i]
    feat_val = X_top.iloc[:, i].values
    
    # 加一点y方向抖动，模拟beeswarm效果
    jitter = np.random.normal(0, 0.08, size=len(shap_feat))
    
    # 关键：将SHAP值加上偏移量
    sc = ax.scatter(shap_feat + shap_offset,
                    np.full_like(shap_feat, y_pos[i], dtype=float) + jitter,
                    c=feat_val,
                    cmap=cmap,
                    s=12,
                    alpha=0.85,
                    edgecolors='none')

# =========================
# 中心线（改为两条，标识左右图的零点）
# =========================
ax.axvline(0, color=NATURE_GREY, linewidth=LINE_WIDTH, linestyle='-')  # 左图零点
ax.axvline(shap_offset, color=NATURE_GREY, linewidth=LINE_WIDTH, linestyle='--', alpha=0.7)  # 右图零点

# =========================
# 坐标轴设置
# =========================
ax.set_yticks(y_pos)
ax.set_yticklabels(top_features, fontsize=TICK_SIZE)

ax.set_xlabel('Mean |SHAP value| (left)     SHAP value (right)')

ax.set_title('Feature importance and SHAP summary')

# x轴范围自动留白（调整右侧范围）
left_lim = -max(top_importance) * 1.25
right_lim = np.max(np.abs(shap_top)) * 1.25 + shap_offset
ax.set_xlim(left_lim, right_lim)

# 隐藏中间空白区域的刻度（可选）
# ax.set_xticks([...])  # 自定义刻度

# 网格线
style_axis(ax)
ax.grid(axis='y', linestyle=':', color=NATURE_LIGHT_GREY, linewidth=0.4, alpha=0.7)

# 子图标识
add_panel_label(ax, 'a', x=-0.08, y=1.03)

# =========================
# 颜色条
# =========================
cbar = plt.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label('Feature value', fontsize=LABEL_SIZE)
cbar.set_ticks([norm.vmin, norm.vmax])
cbar.set_ticklabels(['Low', 'High'])

plt.tight_layout()
plt.savefig('combined_shap_importance_single_axis.png',
            dpi=600, bbox_inches='tight')


# 绘制残差图

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), dpi=300)
residuals = y - y_pred

# ===== 左图：残差散点图 =====
axes[0].scatter(y_pred, residuals,
                color=NATURE_BLUE, alpha=0.75, s=18,
                edgecolor='black', linewidth=LINE_WIDTH)
axes[0].axhline(0, color=NATURE_ORANGE, linestyle='--', linewidth=LINE_WIDTH)
sns.regplot(x=y_pred, y=residuals,
            scatter=False, lowess=True,
            line_kws={'color': NATURE_ORANGE, 'linewidth': 1.0},
            ax=axes[0])

axes[0].set_xlabel('Predicted adsorption energy (eV)')
axes[0].set_ylabel('Residuals (eV)')
axes[0].set_title('Residual scatter')
axes[0].set_ylim(-3, 3)
style_axis(axes[0], grid_axis='y')

# ===== 右图：残差直方图 =====
axes[1].hist(residuals, bins=12, color=NATURE_BLUE,
             alpha=0.75, edgecolor='white', linewidth=LINE_WIDTH, density=True)

sns.kdeplot(residuals, color='black', linewidth=1.0, ax=axes[1])

axes[1].axvline(0, color=NATURE_ORANGE, linestyle='--', linewidth=LINE_WIDTH)
axes[1].set_xlabel('Residuals (eV)')
axes[1].set_ylabel('Density')
axes[1].set_title('Residual distribution')
style_axis(axes[1], grid_axis='y')

# ===== 子图标识 =====
add_panel_label(axes[0], 'a', x=-0.15)
add_panel_label(axes[1], 'b', x=-0.15)

plt.tight_layout()
plt.savefig('residual_analysis.png', dpi=600, bbox_inches='tight')
# plt.show()


# 数据分布小提琴图

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde
from matplotlib import rcParams

# ============ 模拟数据 ============
all_eads = y

# ============ 绘图 - 左右布局 ============
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300,
                                gridspec_kw={'width_ratios': [1, 2]})

# -------- 左图：小提琴图（手动绘制以控制范围） --------
# 计算 KDE，并在 -10 到 10 范围内绘制
kde = gaussian_kde(all_eads, bw_method=0.3)
y_range = np.linspace(-10, 10, 500)
kde_values = kde(y_range)

# 归一化 KDE 值用于绘图宽度
kde_normalized = kde_values / kde_values.max() * 0.4  # 0.4 控制最大宽度

# 绘制对称的小提琴形状
ax1.fill_betweenx(y_range, -kde_normalized, kde_normalized, 
                   color=NATURE_BLUE, alpha=0.65, edgecolor='black',
                   linewidth=LINE_WIDTH)

ax1.set_ylabel('Adsorption energy (eV)')
ax1.set_xticks([])
ax1.set_title('Distribution', pad=6)
style_axis(ax1, grid_axis='y')

# 设置小提琴图纵轴范围为 -10 到 10
ax1.set_ylim(-10, 10)
ax1.set_xlim(-0.6, 0.6)  # 控制横向范围

# 设置左图刻度字号
ax1.tick_params(axis='both', which='major', labelsize=TICK_SIZE)

# 添加均值和中位数线（可选）
mean_val = all_eads.mean()
median_val = np.median(all_eads)
# ax1.axhline(mean_val, color='red', linestyle='--', linewidth=1.5, xmin=0.3, xmax=0.7)
# ax1.axhline(median_val, color='blue', linestyle=':', linewidth=1.5, xmin=0.3, xmax=0.7)

# -------- 右图：直方图 --------
ax2.hist(all_eads, bins=15, color=NATURE_BLUE, alpha=0.7,
         edgecolor='white', linewidth=LINE_WIDTH, density=True, label='Histogram')

# 统计线
ax2.axvline(mean_val, color=NATURE_ORANGE, linestyle='--', linewidth=LINE_WIDTH, label=f'Mean = {mean_val:.2f} eV')
ax2.axvline(median_val, color=NATURE_SKY, linestyle=':', linewidth=LINE_WIDTH, label=f'Median = {median_val:.2f} eV')

ax2.set_xlabel('Adsorption energy (eV)')
ax2.set_ylabel('Density')
ax2.set_title('Adsorption energy distribution on TM-TiS2', pad=6)
ax2.legend(loc='upper right')
style_axis(ax2, grid_axis='y')

# 设置右图刻度字号为 16
ax2.tick_params(axis='both', which='major', labelsize=TICK_SIZE)

# 设置直方图横轴范围
# ax2.set_xlim(-10, 10)

# ============ 添加子图标识 (a)(b) ============
add_panel_label(ax1, 'a', x=-0.25, y=1.08)
add_panel_label(ax2, 'b', x=-0.10, y=1.08)

plt.tight_layout()
plt.savefig('adsorption_energy_violin_histogram_combo.png', dpi=600, bbox_inches='tight')
# plt.show()
