# %%
import numpy as np
import matplotlib.pyplot as plt

# 定义训练集数量和序列数量
num_training_sets = 100
num_sequences = 10
seed = 0

# 理想的预测数组
ideal_prediction = np.array([1 / 6, 1 / 3, 1 / 2, 2 / 3, 5 / 6], dtype=np.float64).reshape(1, 5)

# 定义初始状态
initial_state = np.array([0, 0, 1, 0, 0], dtype=np.int_).reshape(5, 1)


def generate_sequences(num_train_sets, num_seq, rand_seed, max_steps=float('inf'), unique=False):
    """
    生成包含多个序列的训练集。

    参数:
    - num_train_sets: 训练集的数量
    - num_seq: 每个训练集包含的序列数量
    - rand_seed: 随机种子
    - max_steps: 序列的最大步长限制
    - unique: 是否要求序列唯一
    """
    # 设置随机种子
    np.random.seed(rand_seed)

    # 用于保存生成的训练集数据
    data_set = []

    # 不断生成训练集，直到数量达到要求
    while len(data_set) < num_train_sets:
        episode_data = []

        # 生成指定数量的序列
        for _ in range(num_seq):
            sequence = [initial_state]  # 初始化序列，第一步是初始状态
            position = 2  # 初始位置设为2

            # 不断更新位置，直到到达边界
            while True:
                # 随机选择下一步是左移还是右移
                position += np.random.choice([-1, 1])

                # 当到达左边界时
                if position == -1:
                    sequence.append(0)  # 加入终止状态（左端）
                    break

                # 当到达右边界时
                elif position == 5:
                    sequence.append(1)  # 加入终止状态（右端）
                    break

                # 更新当前状态
                else:
                    current_state = np.zeros((5, 1), dtype=np.int_)
                    current_state[position] = 1
                    sequence.append(current_state)  # 将当前状态加入序列

            # 将生成的序列加入episode数据
            episode_data.append(sequence)

        # 判断当前生成的序列长度是否符合最大步长限制
        if np.mean([len(s) for s in episode_data]) <= max_steps:
            data_set.append(episode_data)

            # 返回生成的训练集数据
    return data_set


# %%
# 调用函数生成训练集，指定episode_length为10
train_set = generate_sequences(num_training_sets, num_sequences, seed, max_steps=10)

# 输出生成的训练集
print(train_set)


# %%
# 计算均方根误差（RMS Error）
def calculate_rms_error(estimates, true_values):
    """
    计算估计值与真实值之间的均方根误差（RMS Error）。

    参数:
    - estimates: 估计值数组
    - true_values: 真实值数组

    返回:
    - 均方根误差
    """
    return np.sqrt(np.mean((estimates - true_values) ** 2))


# %%
# 用于测试的TD(lambda)学习函数
def td_lambda_update(lr, w, episode, lambda_value):
    """
    实现TD(lambda)算法的学习更新。

    参数:
    - lr: 学习率
    - w: 当前权重矩阵
    - episode: 单个训练序列
    - lambda_value: lambda值，用于控制学习的衰减程度

    返回:
    - 权重更新值 w_delta
    """
    # 初始化权重更新值和eligibility trace
    w_delta = np.zeros((1, 5))  # 初始化权重增量
    lamb = np.ones((1, 1))  # 初始化lambda eligibility trace
    steps = episode[:-1]  # 获取除了最后一步以外的所有步骤
    final_state = episode[-1]  # 最后一步
    num_steps = len(steps)  # 计算总步数

    # 遍历每个步骤进行更新
    for i in range(num_steps):
        # 提取前i个步骤并构建对应的状态矩阵
        step_sequence = np.array(steps[:i + 1]).reshape(i + 1, -1)

        # 判断是否为最后一步
        if i == num_steps - 1:
            cur_step = steps[-1]
            p_delta = final_state - np.dot(w, cur_step)  # 最后一部时计算预测误差
        else:
            # 非最后一步时，计算相邻两步的预测差值
            p_delta = np.dot(w, steps[i + 1]) - np.dot(w, steps[i])

        # 更新权重增量值
        w_delta += lr * p_delta * np.sum(np.dot(lamb.T, step_sequence), axis=0)

        # 更新lamb eligibility trace
        lamb = np.concatenate((lamb * lambda_value, np.ones((1, 1))))

    return w_delta


# %%
# 用于测试并生成fig3的TD(lambda)学习函数
def generate_td_lambda_fig3(lambda_values, learning_rate, training_set, tolerance):
    """
    使用TD(lambda)算法对多个lambda值进行测试，并生成图像数据。

    参数:
    - lambda_values: 不同lambda值的列表
    - learning_rate: 学习率
    - training_set: 训练数据集
    - tolerance: 收敛条件阈值

    返回:
    - 平均误差列表
    """
    errors = []  # 用于存储不同lambda下的误差

    # 遍历每个lambda值
    for lambda_value in lambda_values:
        print(f"当前 lambda 值为: {lambda_value}")
        temp_errors = []  # 用于临时存储当前lambda下的误差

        # 遍历训练集中每个序列
        for episode in training_set:
            w = np.random.rand(1, 5)  # 初始化权重为随机值

            # 不断更新权重，直到收敛
            while True:
                # 对每个序列中的每个训练集项进行TD(lambda)更新
                w_delta = np.sum([td_lambda_update(learning_rate, w, epi, lambda_value) for epi in episode], axis=0)

                # 判断是否收敛，若w_delta的范数大于设定的收敛阈值，则继续更新权重
                if np.linalg.norm(w_delta) > tolerance:
                    w += w_delta  # 更新权重
                else:
                    break  # 收敛后跳出循环

            # 计算当前权重与理想值之间的均方根误差，并存入临时误差列表
            error = calculate_rms_error(w, ideal_prediction)
            temp_errors.append(error)

        # 计算并存储当前lambda值下的平均误差
        errors.append(np.mean(temp_errors))

    return errors


# %%
# 配置用于生成图3的数据
learning_rate = 0.01  # 学习率
convergence_criteria = 0.001  # 收敛标准
lambda_values = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1]  # lambda值列表

# 调用生成误差数据的函数
lambda_error_list = generate_td_lambda_fig3(lambda_values, learning_rate, train_set, convergence_criteria)

# %%
plt.subplots(figsize=(8, 8), dpi=150)  # 调整为更大尺寸和更高分辨率
plt.plot(lambda_error_list, marker='o', linestyle='-', color='royalblue', linewidth=3)  # 改变标记形状为圆形，线型为实线，颜色为深蓝色，线宽为3

# 修改y轴标签的字体大小和颜色
plt.ylabel('RMS Error (α = {:.2f})'.format(learning_rate), fontsize=16, color='navy')

# 修改x轴标签的字体大小和颜色
plt.xlabel('Lambda (λ)', fontsize=16, color='navy')

# 设置x轴刻度标签字体大小和颜色
plt.xticks(range(len(lambda_error_list)), [str(l) for l in lambda_values], fontsize=14, color='black')

# 设置y轴刻度标签字体大小和颜色
plt.yticks(fontsize=14, color='black')

# 设置标题字体大小、加粗和颜色
plt.title('Replication Plot of Figure 3 in Sutton et al. Paper', fontsize=18, fontweight='bold', color='maroon')

# 增加网格线，设置为虚线，颜色为深灰色，透明度为0.8
plt.grid(True, linestyle='--', color='darkgray', alpha=0.8)

# 设置背景颜色为淡灰色
plt.gca().set_facecolor('#eaeaea')

# 显示图像
plt.show()


# %%
# 用于生成图4的TD(lambda)学习函数
def generate_td_lambda_fig4(training_set, lambda_values, learning_rates):
    """
    生成图4的TD(lambda)学习过程。

    参数:
    - training_set: 训练数据集
    - lambda_values: lambda值列表
    - learning_rates: 学习率列表

    返回:
    - 各lambda值下的误差历史记录字典
    """
    # 记录不同lambda值的结果
    evaluation_results = {}

    # 遍历lambda列表 [0.0, 0.3, 0.8, 1.0]
    for lambda_value in lambda_values:
        print(f"Training with Lambda {np.round(lambda_value, decimals=2)}")

        # 保存当前lambda值的误差列表
        lambda_errors = []

        # 遍历学习率列表
        for learning_rate in learning_rates:
            batch_errors = []  # 保存每批次的误差

            # 遍历训练集中的每批数据
            for batch in training_set:
                # 初始化权重为0.5
                weights = np.ones((1, 5)) * 0.5

                # 遍历每个序列进行权重更新
                for sequence in batch:
                    weights += td_lambda_update(learning_rate, weights, sequence, lambda_value)

                # 每批次评估误差，并将误差存入批次误差列表
                error = calculate_rms_error(weights, ideal_prediction)
                batch_errors.append(error)

            # 计算当前学习率下的平均误差并保存
            lambda_errors.append(np.mean(batch_errors))

        # 保存当前lambda值的误差历史记录
        evaluation_results[lambda_value] = lambda_errors

    return evaluation_results


# 图4的配置
lambda_values = [0.0, 0.3, 0.8, 1.0]  # lambda值列表
learning_rates = np.arange(13) * 0.05  # 学习率范围从0到0.6

print('Lambda Value List (λ):', lambda_values)
print('Learning Rate List (α):', learning_rates)

# 生成误差历史记录
evaluation_results = generate_td_lambda_fig4(train_set, lambda_values, learning_rates)

# 对于lambda为1.0的误差，截断y轴的误差大于0.7的部分
for i in range(len(evaluation_results[1.0])):
    if evaluation_results[1.0][i] > 0.7:
        break
evaluation_results[1.0] = evaluation_results[1.0][:i + 1]

# 绘制带有更新样式的图形
plt.subplots(figsize=(8, 8), dpi=150)  # 增大图像尺寸和分辨率

# 自定义颜色和线型列表
colors = ['royalblue', 'orange', 'limegreen', 'crimson']  # 更改颜色
linestyles = ['-', '--', '-.', ':']  # 不同的线条样式

# 遍历lambda值，绘制每条曲线
for idx, lambda_value in enumerate(lambda_values):
    plt.plot(evaluation_results[lambda_value],
             label='λ = {}'.format(np.round(lambda_value, decimals=2)),  # 显示lambda值
             marker='o',  # 更改标记形状为圆形
             linestyle=linestyles[idx],  # 使用自定义线型
             color=colors[idx],  # 使用自定义颜色
             linewidth=3,  # 加粗线宽为3
             markersize=8)  # 增大标记大小

# 设置x轴标签和样式
plt.xlabel('Learning Rate (α)', fontsize=16, color='navy')  # 更改字体大小和颜色

# 设置y轴标签和样式
plt.ylabel('RMS Error', fontsize=16, color='navy')  # 更改字体大小和颜色

# 设置x轴刻度并显示部分学习率值
plt.xticks([0, 2, 4, 6, 8, 10, 12],
           np.array([str(np.round(lr, decimals=2)) for lr in learning_rates])[[0, 2, 4, 6, 8, 10, 12]],
           fontsize=14, color='black')

# 设置y轴刻度的字体大小和颜色
plt.yticks(fontsize=14, color='black')

# 调整图例字体大小，并自动选择最佳位置
plt.legend(loc='best', fontsize=14)

# 设置图标题，并加粗字体
plt.title('Replication Plot of Figure 4 in Sutton et al. Paper', fontsize=18, fontweight='bold', color='maroon')

# 添加网格线，设置为虚线，并调整透明度和颜色
plt.grid(True, linestyle='--', color='darkgray', alpha=0.8)

# 设置背景颜色为浅灰色
plt.gca().set_facecolor('#eaeaea')

# 显示图像
plt.show()

# %%
def td_lambda_learning_fig5(train_set, lambda_list, lr_list):
    # 记录不同 lambda 的结果
    evaluation_history_dict = dict()
    # 遍历每个 lambda 值
    for lambda_val in lambda_list:
        print('Training with Lambda {}'.format(np.round(lambda_val, decimals=2)))
        # 保存每个 lambda 的结果
        lambda_error_list = []
        for learning_rate in lr_list:
            # 保存每个批次的结果
            batch_error_list = []
            # 遍历每个批次
            for batch in train_set:
                # 初始化权重 w
                w = np.ones((1, 5)) * 0.5
                # 开始权重更新
                for seq in batch:
                    # 更新每个序列后的权重
                    w += td_lambda_update(learning_rate, w, seq, lambda_val)
                # 计算误差
                error = calculate_rms_error(w, ideal_prediction)
                batch_error_list.append(error)
            # 计算每 100 个训练集的平均误差
            lambda_error_list.append(np.mean(batch_error_list))
        evaluation_history_dict[lambda_val] = lambda_error_list
    return evaluation_history_dict


# 配置图表5的参数
lambda_list = np.arange(0, 1.1, 0.1)
lr_list = np.arange(13) * 0.05
evaluation_history_dict = td_lambda_learning_fig5(train_set, lambda_list, lr_list)

# 找到每个 lambda 的最佳 alpha
best_lr_list = []

for lambda_val in evaluation_history_dict:
    best_lr_index = np.argmin(evaluation_history_dict[lambda_val])
    best_lr = lr_list[best_lr_index]
    best_lr_list.append(np.round(best_lr, decimals=2))

# 保存每个 lambda 的误差结果
lambda_error_list = []
# 遍历每个 lambda 值
for lambda_val, learning_rate in zip(np.round(lambda_list, decimals=2), best_lr_list):
    # 保存每个批次的结果
    batch_error_list = []
    # 遍历批次
    for batch in train_set:
        # 初始化权重 w
        w = np.ones((1, 5)) * 0.5
        # 开始权重更新
        for seq in batch:
            # 更新每个序列后的权重
            w += td_lambda_update(learning_rate, w, seq, lambda_val)
        # 计算误差
        error = calculate_rms_error(w, ideal_prediction)
        batch_error_list.append(error)
    # 计算每 100 个训练集的平均误差
    lambda_error_list.append(np.mean(batch_error_list))

# 绘制带更新样式的图表
plt.subplots(figsize=(8, 8), dpi=150)  # 增大尺寸和分辨率
plt.plot(lambda_error_list, marker='o', linestyle='-', color='red', linewidth=2, markersize=6)  # 更改颜色、线型和标记

# 设置 y 轴的刻度范围，确保完整显示
plt.ylim(0.08, 0.18)  # 手动设置 y 轴范围到 0.25

plt.ylabel('RMS Error Using Best α', fontsize=16, color='darkblue')  # 更改字体大小和颜色
plt.xlabel('Lambda (λ)', fontsize=16, color='darkblue')  # 更改字体大小和颜色

plt.xticks([0, 2, 4, 6, 8, 10],
           np.round(np.array(lambda_list), decimals=2)[[0, 2, 4, 6, 8, 10]],
           fontsize=14, color='black')
plt.yticks(fontsize=14, color='black')

plt.title('Replication Plot of Figure 5 in Sutton et al. Paper', fontsize=18, fontweight='bold',
          color='darkred')  # 更大标题并加粗

plt.grid(True, linestyle=':', color='gray', alpha=0.7)  # 设置虚线网格
plt.gca().set_facecolor('#f7f7f7')  # 设置背景颜色

plt.show()

