"""框架核心：参数注册表、过程接口、执行路径与 run 入口。

新增组分时不应修改本目录（设计方案原则 3）。
"""

import jax

# 守恒检查与 CPU 逐位复现都要求双精度
jax.config.update("jax_enable_x64", True)
