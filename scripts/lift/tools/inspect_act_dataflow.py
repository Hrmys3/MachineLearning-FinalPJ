"""ACT数据流采样入口；使用独立输出目录。"""
import runpy

if __name__ == '__main__':
    runpy.run_module('mlpj.lift.tools.inspect_act_dataflow',run_name='__main__')
