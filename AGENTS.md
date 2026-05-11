# CLAUDE.md

## 语言规则

- 与用户沟通：中文
- README 文档：中文
- 文件顶部注释：英文
- 代码标识符：保持原始形式

## 三层文档维护规则

**每次完成任务（新增/修改/删除文件或模块）后，在结束回复前必须检查以下三层文档：**

### 第一层：`/README.md`

- 若新增业务模块（以文件夹为单位的内聚业务逻辑），在根 `README.md` 的模块列表中添加对应行
- 若删除模块，从模块列表中移除对应行
- 若修改项目整体架构，更新简介或快速启动命令

### 第二层：模块目录下的 `README.md`

- 若新增模块目录，必须同时创建该目录下的 `README.md`，包含：模块职责、对外接口、内部结构、依赖模块
- 若修改模块的对外接口或内部文件结构，同步更新对应 `README.md`

### 第三层：生产代码文件顶部注释

```py
"""
@file <filename>
@description <one-line description of what this file does>

Dependencies:
- Depends on `<path>` for <reason>.
"""
```
* 适用范围：所有 .py 文件（测试文件除外）
* 若新增生产代码文件，必须添加顶部注释
* 若文件核心职责发生变化，必须同步更新注释
* Dependencies：
    * 仅写项目内部模块
    * 不写标准库、第三方库
    * 每项说明“为什么依赖”
    * 若无项目内依赖：
"""
@file <filename>
@description <one-line description of what this file does>

Dependencies: none
"""

### 完成确认

每次任务结束时，在回复末尾明确说明：
- ✅ 文档已更新（列出具体变更）
- 或：文档无需更新（说明原因）
