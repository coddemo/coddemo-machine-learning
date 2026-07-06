from pathlib import Path
import sys

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.plot_style_util import (
    set_2d_axes_style,
    set_3d_axes_style,
    set_colorbar_style,
    set_legend_style,
)


def predict_value(x, weight, bias):
    """
    预测值 ŷ = w * x + b。
    :param x: 输入特征
    :param weight: 斜率
    :param bias: 截距
    :return: 预测值 ŷ
    """
    return weight * x + bias


def mse_cost(x, y, weight, bias):
    """
    均方误差 J(w, b) = 1/(2m) * Σ(ŷ - y)^2
    :param x: 输入特征
    :param y: 真实值
    :param weight: 斜率
    :param bias: 截距
    :return: 均方误差 J(w, b)
    """
    error = predict_value(x, weight, bias) - y  # 误差
    return np.mean(error ** 2) / 2


def simple_linear_regression():
    # 所有图片都会保存到项目根目录的 outputs/models/simple_linear_regression 下。
    output_dir = PROJECT_ROOT / "outputs" / "models" / "simple_linear_regression"
    output_dir.mkdir(parents=True, exist_ok=True)
    regression_path = output_dir / "linear_regression.png"
    surface_path = output_dir / "mse_cost_surface_3d.png"
    contour_path = output_dir / "mse_cost_contour_2d.png"
    overview_path = output_dir / "simple_linear_regression_overview.png"

    # 生成数据集
    min_x = 0.5  # 调整横轴范围
    max_x = 10.0  # 调整横轴范围
    data_num = 70  # 数据数量
    loc = 0.0  # 正态分布均值
    scale = 1.15  # scale 控制数据点的离散程度：越大越散，越小越接近一条直线。
    rng = np.random.default_rng(seed=7)  # 固定随机种子，让后续生成的随机数可以重复。
    x = np.linspace(min_x, max_x, data_num)  # 在 min_x 到 max_x 之间生成 data_num 个 x
    y = 1.15 * x + 0.65 + rng.normal(loc=loc, scale=scale, size=x.shape)  # y 的真实趋势是 1.15 * x + 0.65，再加上一些随机噪声。

    # 拟合一元线性回归模型
    weight, bias = np.polyfit(x, y, deg=1)  # 根据与有的数据 x 与 y，拟合出一条直线（y = weight * x + bias）。
    min_cost = mse_cost(x, y, weight, bias)  # min_cost 是当前最优拟合线对应的成本函数值（误差曲面的最低点）。

    # 准备用于画成本函数的 w、b 网格，以及 w、b 对应的成本函数值 J(w, b)。
    weight_range = np.linspace(weight - 4.0, weight + 4.0, 180)  # 范围越大，图三能看到的等高线环越多。点数 180 越大，曲面越细腻但计算越多。
    bias_range = np.linspace(bias - 14.0, bias + 14.0, 180)  # 范围越大，图三能看到的等高线环越多。点数 180 越大，曲面越细腻但计算越多。
    weights, biases = np.meshgrid(
        weight_range,
        bias_range
    )  # 把一维的 w、b 范围展开成二维网格，得到每一组 (weight, bias)，weights[row, col] 表示某个候选斜率 w，biases[row, col] 表示某个候选截距 b。
    predictions = (
            weights[..., np.newaxis] * x + biases[..., np.newaxis]
    )  # 一次性计算所有网格点的预测值，得到每一组 (weight, bias) 对应的预测值。
    costs = np.mean((predictions - y) ** 2, axis=2) / 2  # 对每一组 (weight, bias)，分别计算它在全部数据点上的平均平方误差。

    # line_x、line_y 用于画回归直线。
    line_x = np.linspace(x.min() - 0.5, x.max() + 0.5, 200)  # 200 个点能让线条看起来更平滑。
    line_y = predict_value(line_x, weight, bias)

    # 图一：平面坐标系中的一元线性回归，scatter 画训练数据点，plot 画拟合出来的直线。
    figure_regression, axes_regression = plt.subplots(figsize=(8, 5), facecolor="#000000")
    axes_regression.scatter(
        x,
        y,
        color="#22d3ee",
        edgecolors="#ffffff",
        linewidths=0.55,
        alpha=0.9,
        label="training data",
        zorder=3,
    )
    axes_regression.plot(
        line_x,
        line_y,
        color="#facc15",
        linewidth=2.5,
        label=f"fit: y = {weight:.2f}x + {bias:.2f}",
    )
    axes_regression.set_title("Simple Linear Regression")
    axes_regression.set_xlabel("x")
    axes_regression.set_ylabel("y")
    set_2d_axes_style(axes_regression)
    set_legend_style(axes_regression.legend())
    figure_regression.tight_layout()
    figure_regression.savefig(
        regression_path,
        dpi=160,
        facecolor=figure_regression.get_facecolor(),
    )  # dpi 控制导出清晰度，facecolor 保证保存后的图片背景也是黑色。

    # 图二：三维空间坐标系中的成本函数曲面，x 轴是 weight，y 轴是 bias，z 轴是 J(w, b)，曲面越低，说明这一组 w、b 对数据的拟合误差越小
    figure_surface = plt.figure(figsize=(8, 6), facecolor="#000000")
    axes_surface = figure_surface.add_subplot(111, projection="3d")
    surface = axes_surface.plot_surface(
        weights,
        biases,
        costs,
        cmap="plasma",
        alpha=0.9,
        linewidth=0,
        antialiased=True,
    )
    axes_surface.scatter(
        weight,
        bias,
        min_cost,
        color="#22d3ee",
        s=70,
        label="minimum"
    )  # 用亮色点标出拟合得到的最优参数位置，也就是成本函数的最低区域。
    axes_surface.set_title("MSE Cost Function Surface")
    axes_surface.set_xlabel("weight (w)")
    axes_surface.set_ylabel("bias (b)")
    axes_surface.set_zlabel("J(w, b)")
    set_3d_axes_style(axes_surface)
    set_legend_style(axes_surface.legend())
    colorbar_surface = figure_surface.colorbar(
        surface,
        ax=axes_surface,
        shrink=0.65,
        label="cost",
    )
    set_colorbar_style(colorbar_surface)
    figure_surface.tight_layout()
    figure_surface.savefig(
        surface_path,
        dpi=160,
        facecolor=figure_surface.get_facecolor(),
    )

    # 图三：成本函数的二维等高线图，这是把三维曲面从上往下看。每一圈代表相同的成本函数值。figsize（Figure 的尺寸大小）比前两张小。levels 越大，显示出来的环越多、越密。
    figure_contour, axes_contour = plt.subplots(figsize=(6.2, 4.8), facecolor="#000000")
    contour_fill = axes_contour.contourf(
        weights,
        biases,
        costs,
        levels=70,
        cmap="plasma"
    )
    contour_lines = axes_contour.contour(
        weights,
        biases,
        costs,
        levels=30,
        colors="white",
        linewidths=0.55,
        alpha=0.72,
    )
    axes_contour.clabel(contour_lines, inline=True, fontsize=7, fmt="%.1f",
                        colors="#ffffff")  # 给部分等高线标出数值，便于观察越靠中心误差越小。
    axes_contour.scatter(weight, bias, color="#22d3ee", s=70, label="minimum", zorder=3)
    axes_contour.set_title("MSE Cost Function Contour")
    axes_contour.set_xlabel("weight (w)")
    axes_contour.set_ylabel("bias (b)")
    set_2d_axes_style(axes_contour)
    set_legend_style(axes_contour.legend())
    colorbar_contour = figure_contour.colorbar(contour_fill, ax=axes_contour, label="J(w, b)")
    set_colorbar_style(colorbar_contour)
    figure_contour.tight_layout()
    figure_contour.savefig(
        contour_path,
        dpi=160,
        facecolor=figure_contour.get_facecolor(),
    )

    # 图四：把前三张图片合并成一张总览图，方便一次性查看线性回归、成本函数曲面和等高线。
    overview_images = [
        (regression_path, "Linear Regression"),
        (surface_path, "MSE Surface"),
        (contour_path, "MSE Contour"),
    ]
    figure_overview, axes_overview = plt.subplots(1, 3, figsize=(18, 6), facecolor="#000000")
    for axes, (image_path, title) in zip(axes_overview, overview_images):
        axes.imshow(mpimg.imread(image_path))
        axes.set_title(title, color="#ffffff")
        axes.set_axis_off()
    figure_overview.tight_layout(pad=1.2)
    figure_overview.savefig(
        overview_path,
        dpi=160,
        facecolor=figure_overview.get_facecolor(),
    )

    # 展示所有图形
    plt.show()


if __name__ == "__main__":
    simple_linear_regression()
