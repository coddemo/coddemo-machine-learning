def set_2d_axes_style(axes):
    """
    设置 2D 坐标系样式。
    :param axes: matplotlib.axes.Axes 对象
    :return: None
    """
    axes.set_facecolor("#000000")  # 设置坐标系背景为黑色
    axes.title.set_color("#ffffff")  # 设置标题颜色为白色
    axes.xaxis.label.set_color("#ffffff")  # 设置 x 轴标签颜色为白色
    axes.yaxis.label.set_color("#ffffff")  # 设置 y 轴标签颜色为白色
    axes.tick_params(colors="#ffffff")  # 设置刻度线颜色为白色
    for spine in axes.spines.values():  # 遍历所有坐标轴边框
        spine.set_color("#ffffff")  # 设置坐标轴边框颜色为白色
    axes.grid(True, color="#ffffff", alpha=0.18, linewidth=0.8)  # 设置网格线颜色为白色，透明度为 0.18，线宽为 0.8


def set_3d_axes_style(axes):
    """
    设置 3D 坐标系样式。
    :param axes: matplotlib.axes.Axes 对象
    :return: None
    """
    axes.set_facecolor("#000000")  # 设置坐标系背景为黑色
    axes.title.set_color("#ffffff")  # 设置标题颜色为白色
    axes.xaxis.label.set_color("#ffffff")  # 设置 x 轴标签颜色为白色
    axes.yaxis.label.set_color("#ffffff")  # 设置 y 轴标签颜色为白色
    axes.zaxis.label.set_color("#ffffff")  # 设置 z 轴标签颜色为白色
    axes.tick_params(colors="#ffffff")  # 设置刻度线颜色为白色
    for axis in (axes.xaxis, axes.yaxis, axes.zaxis):  # 遍历 x、y、z 三个坐标轴
        axis.pane.set_facecolor((0, 0, 0, 1))  # 设置 3D 面板背景为黑色（pane 是 3D 图背后的三个坐标面）
        axis.pane.set_edgecolor("#ffffff")  # 设置 3D 面板边框颜色为白色
        axis._axinfo["grid"]["color"] = (1, 1, 1, 0.18)  # 设置网格线颜色为白色，透明度为 0.18
        axis._axinfo["axisline"]["color"] = (1, 1, 1, 1)  # 设置坐标轴线颜色为白色


def set_legend_style(legend):
    """
    设置图例样式。
    :param legend: matplotlib.legend.Legend 对象
    :return: None
    """
    legend.get_frame().set_facecolor("#000000")  # 设置图例背景为黑色
    legend.get_frame().set_edgecolor("#ffffff")  # 设置图例边框为白色
    for text in legend.get_texts():
        text.set_color("#ffffff")  # 设置图例文字颜色为白色


def set_colorbar_style(colorbar):
    """
    设置颜色条样式。
    :param colorbar: matplotlib.colorbar.Colorbar 对象
    :return: None
    """
    colorbar.ax.set_facecolor("#000000")  # 设置颜色条背景为黑色
    colorbar.ax.yaxis.label.set_color("#ffffff")  # 设置颜色条标签颜色为白色
    colorbar.ax.tick_params(colors="#ffffff")  # 设置颜色条刻度线颜色为白色
    colorbar.outline.set_edgecolor("#ffffff")  # 设置颜色条边框颜色为白色
