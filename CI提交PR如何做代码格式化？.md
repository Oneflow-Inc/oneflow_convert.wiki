oneflow_onnx ci加上black来做简单code format的功能，后续提交代码需要使用black==19.10b0做一把code format。由于pylint需要做的改动太大，暂时没有做高级的静态检查，悉知。

本地做格式化的命令为：

```shell
black -l 200 xxx.py
```