"""
华为比赛数据探索与LightGBM Baseline
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============== 1. 数据加载 ==============
print("=" * 50)
print("1. 数据加载")
print("=" * 50)

# 数据路径
train_path = r"c:\Users\27147\Downloads\华为比赛\1780886490950118786\线上阶段数据集\AI数据集\train_data.csv"
test_path = r"c:\Users\27147\Downloads\华为比赛\1780886490950118786\线上阶段数据集\AI数据集\test_data.csv"
parameter_path = r"c:\Users\27147\Downloads\华为比赛\1780886490950118786\线上阶段数据集\AI数据集\parameter.csv"
weather_path = r"c:\Users\27147\Downloads\华为比赛\1780886490950118786\线上阶段数据集\AI数据集\weather.csv"

# 加载数据
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)
param_df = pd.read_csv(parameter_path)
weather_df = pd.read_csv(weather_path)

print(f"训练集形状: {train_df.shape}")
print(f"测试集形状: {test_df.shape}")
print(f"小区参数形状: {param_df.shape}")
print(f"天气数据形状: {weather_df.shape}")

# ============== 2. 数据探索 ==============
print("\n" + "=" * 50)
print("2. 数据探索")
print("=" * 50)

# 训练集基本信息
print("\n训练集列名:", train_df.columns.tolist())
print("\n训练集前5行:")
print(train_df.head())

# 小区数量
print(f"\n小区数量: {train_df['小区名称'].nunique()}")
print(f"时间范围: {train_df['时间'].min()} ~ {train_df['时间'].max()}")

# NIL值统计
print("\n测试集NIL值统计:")
for col in test_df.columns:
    nil_count = (test_df[col] == 'NIL').sum()
    if nil_count > 0:
        print(f"  {col}: {nil_count} ({nil_count/len(test_df)*100:.1f}%)")

# ============== 3. 数据预处理 ==============
print("\n" + "=" * 50)
print("3. 数据预处理")
print("=" * 50)

def preprocess_data(df, is_train=True):
    """数据预处理"""
    df = df.copy()
    
    # 转换时间列
    df['时间'] = pd.to_datetime(df['时间'])
    
    # 基本时间特征
    df['hour'] = df['时间'].dt.hour
    df['day'] = df['时间'].dt.day
    df['weekday'] = df['时间'].dt.weekday
    df['is_weekend'] = (df['weekday'] >= 5).astype(int)
    
    # 判断是否高峰期 (7-9, 18-20)
    df['is_rush_hour'] = ((df['hour'] >= 7) & (df['hour'] <= 9) | 
                           (df['hour'] >= 18) & (df['hour'] <= 20)).astype(int)
    
    return df

# 预处理
train_df = preprocess_data(train_df, is_train=True)
test_df = preprocess_data(test_df, is_train=False)

print("时间特征提取完成")
print(f"训练集时间范围: {train_df['时间'].min()} ~ {train_df['时间'].max()}")
print(f"测试集时间范围: {test_df['时间'].min()} ~ {test_df['时间'].max()}")

# ============== 4. 特征工程 ==============
print("\n" + "=" * 50)
print("4. 特征工程")
print("=" * 50)

# 目标列
target_cols = ['小区上行平均激活用户数', '小区下行平均激活用户数', 
               '下行平均使用的PRB个数', '上行平均使用的PRB个数']

def create_lag_features(df, group_col='小区名称', target_cols=target_cols):
    """创建滞后特征"""
    df = df.sort_values(['小区名称', '时间'])
    
    for col in target_cols:
        # 转换为数值（处理可能的NIL）
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 按小区分组创建滞后特征
    for col in target_cols:
        for lag in [1, 3, 6, 12, 24]:
            df[f'{col}_lag{lag}'] = df.groupby(group_col)[col].shift(lag)
    
    # 滚动统计特征
    for col in target_cols:
        df[f'{col}_rolling_mean_6'] = df.groupby(group_col)[col].transform(
            lambda x: x.shift(1).rolling(window=6, min_periods=1).mean())
        df[f'{col}_rolling_std_6'] = df.groupby(group_col)[col].transform(
            lambda x: x.shift(1).rolling(window=6, min_periods=1).std())
    
    return df

print("创建滞后和滚动统计特征...")

# ============== 5. 合并小区参数 ==============
print("\n合并小区参数...")

# 小区参数预处理
param_df = param_df.rename(columns={'标准小区名称': '小区名称'})
train_df = train_df.merge(param_df, on='小区名称', how='left')
test_df = test_df.merge(param_df, on='小区名称', how='left')

print(f"合并后训练集形状: {train_df.shape}")
print(f"合并后测试集形状: {test_df.shape}")

# 场景类型编码
scene_mapping = {'乡镇': 0, '风景区': 1, '城区道路': 2, '高速公路': 3, 
                 '村庄': 4, '高校': 5, '商业中心': 6, '工业园区': 7, 
                 '写字楼': 8, '其他': 9}
train_df['场景编码'] = train_df['覆盖场景'].map(scene_mapping)
test_df['场景编码'] = test_df['覆盖场景'].map(scene_mapping)

# ============== 6. 构建训练数据 ==============
print("\n" + "=" * 50)
print("6. 构建训练数据")
print("=" * 50)

# 对测试集标识NIL行（需要预测）
test_df['is_nil'] = (test_df[target_cols[0]] == 'NIL')

# 创建滞后特征（需要先排序和合并）
all_df = pd.concat([train_df, test_df], ignore_index=True)
all_df = all_df.sort_values(['小区名称', '时间'])
all_df = create_lag_features(all_df)

# 分离回训练集和测试集
train_merged = all_df[all_df['is_nil'] == False].copy()
test_merged = all_df[all_df['is_nil'] == True].copy()

print(f"训练样本数: {len(train_merged)}")
print(f"需要预测的样本数: {len(test_merged)}")

# 特征列
feature_cols = ['hour', 'day', 'weekday', 'is_weekend', 'is_rush_hour',
                '方位角', '横坐标（KM）', '纵坐标（KM）', '场景编码']

# 添加滞后特征
for col in target_cols:
    for lag in [1, 3, 6, 12, 24]:
        feature_cols.append(f'{col}_lag{lag}')
    feature_cols.append(f'{col}_rolling_mean_6')
    feature_cols.append(f'{col}_rolling_std_6')

# 检查可用特征
available_features = [col for col in feature_cols if col in train_merged.columns]
print(f"\n可用特征数: {len(available_features)}")

# ============== 7. 训练模型 ==============
print("\n" + "=" * 50)
print("7. 训练LightGBM模型")
print("=" * 50)

# 准备数据
train_merged = train_merged.dropna(subset=target_cols)

# 简单训练一个模型作为示例
results = {}

for target in target_cols:
    print(f"\n训练模型: {target}")
    
    # 准备数据
    X = train_merged[available_features].fillna(0)
    y = train_merged[target]
    
    # 划分训练验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42)
    
    # LightGBM参数
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'n_jobs': -1
    }
    
    # 创建数据集
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    # 训练
    model = lgb.train(
        params,
        train_data,
        num_boost_round=500,
        valid_sets=[train_data, val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
    )
    
    # 验证集评估
    val_pred = model.predict(X_val)
    val_rmse = np.sqrt(np.mean((y_val - val_pred) ** 2))
    print(f"验证集RMSE: {val_rmse:.4f}")
    
    results[target] = {
        'model': model,
        'rmse': val_rmse
    }

# ============== 8. 预测 ==============
print("\n" + "=" * 50)
print("8. 生成预测")
print("=" * 50)

# 对测试集进行预测
predictions = {}

for target in target_cols:
    print(f"预测: {target}")
    
    # 准备测试数据
    X_test = test_merged[available_features].fillna(0)
    
    # 预测
    pred = results[target]['model'].predict(X_test)
    predictions[target] = pred
    
    print(f"  预测完成，样本数: {len(pred)}")
    print(f"  预测值范围: {pred.min():.2f} ~ {pred.max():.2f}")

# ============== 9. 保存结果 ==============
print("\n" + "=" * 50)
print("9. 保存结果")
print("=" * 50)

# 创建提交格式
submission = test_merged[['时间', '小区名称']].copy()

for target in target_cols:
    submission[target] = predictions[target]

# 保存
output_path = r"c:\Users\27147\Downloads\华为比赛\submission.csv"
submission.to_csv(output_path, index=False)
print(f"结果已保存到: {output_path}")
print(f"提交文件形状: {submission.shape}")
print("\n提交文件预览:")
print(submission.head(10))

print("\n" + "=" * 50)
print("完成!")
print("=" * 50)
