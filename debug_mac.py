import os,sys,unittest
os.environ["CI"]="1"
sys.path.insert(0,"tests")
sys.argv=["x"]
import test_blender as t
t.bquad_remesher.register()
t.RemeshTest.setUpClass() if hasattr(t.RemeshTest,"setUpClass") else None
orig=t.RemeshTest.engine_log
def el(self):
    r,l=orig(self); print(l); return r,l
t.RemeshTest.engine_log=el
unittest.TextTestRunner().run(t.RemeshTest("test_small_step_on_a_dense_shape_is_kept"))
