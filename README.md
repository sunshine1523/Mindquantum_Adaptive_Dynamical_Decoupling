# Mindquantum_Adaptive_Dynamical_Decoupling

#### 介绍
Mindquantum recurrence of the paper "ADAPRT, Reducing Error in Qubits by Adaptive Dynamic Decoupling"

### 日期 6.26-7.7

#### 本周工作
精读文献，正确理解文章整体思路，搭建代码的整体框架，创建所需的支持函数。

#### 后续计划
结合mindquantum补充函数细节，将整体流程大致走通，暂时不添加诱饵线路的生成，用简单的线路进行测试。

#### 存在疑问
暂无，等后续应用mindquantum API的时候再进行更新

### 日期 7.8-7.15

#### 本周工作
补充支持函数细节，已完成初步的DD过程，在QFT-6的测试线路的空闲时间插入XYXY门，并生成64种不同的插入组合。

#### 后续计划
无噪声模拟器对空闲错误不敏感，计划补充去极化噪声ChannelAdder，修改一些代码实现细节(比如目前的线路图对插入DD的形式不明显以及一个时间戳内全部被CX门填满会报错等问题)，如果有时间再添加诱饵线路的生成。

#### 存在疑问
1. 对于mindquantum选取那几个原生门比较合适呢，目前设置的为X/CX,U3,Barrier,RZ,SX和measure。
2. compile_circuit函数我选用的规则是BasicDecompose()和swap_decompose()，是否还有其他的推荐。