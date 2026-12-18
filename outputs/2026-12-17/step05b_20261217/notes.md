# Step 05-B｜运行说明

从项目根目录在原环境使用 .venv/bin/python，离线模型缓存为 Step 00 版本。训练均使用新的输出目录。重复训练应先指定新实验名称以保留本批结果。

1. 运行 audit.py 核对原始数据、标签及分词，导出 train_supported.json。对照数据仅修改训练目标 grounding。原始训练文件和验证文件未改动。
2. 用 sft.sweep 依次运行 grid.yaml、support_grid.yaml、support16_grid.yaml。后两项由 queue.sh 调用。日志为 train.log、support.log、support16.log。
3. 运行 validation.py，保留 Step 05 已生成且权重相同的四组验证预测。运行 analyze.py 按事前记录的 [补充规则](criteria.md) 汇总。不重打分历史开发结果。
4. 运行 probe.sh，比较相同前缀下的预测概率。探针使用参考答案构造前缀，不能与自由生成得分混用。

5. role.py 与 role_dev.py 只在内存中改写一个字段说明。核验以 messages 和 arguments.role_variant 为准，原有系统 prompt 版本和哈希对应修改前模板。role_check.py 和 role_results.py 分别汇总验证与开发结果。
6. dev.py 读取锁定的 selection.json，将筛选候选与预先固定的高学习率引用对照分开评估。初次脚本调用因参数数量错误在新推理前退出，保留 dev_initial.log，修正后完整执行。run_dev.sh 执行开发集对照与角色试验。summarize_probe.py 汇总固定前缀结果。
7. 报告中 support 为 lr 1e-3/r32，support16 为 1e-4/r16。模型计算时的验证标签始终为原始版本。phase B 对 invalid 的 Groundedness、Diff F1 和一致性诊断记零，原始 Confounder Recall 沿用主评分器空标注得 1 规则。使用场景的自动规则不是专家评审。
