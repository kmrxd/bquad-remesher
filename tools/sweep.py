"""Experiment: remesh a detailed smooth shape with different field settings."""
import os, subprocess, sys, json

CONFIGS = [{"BQUAD_TRACE_LOOSE": 1, "A": 0}, {"A": 0}]
if len(sys.argv) > 1 and sys.argv[1] == "one":
    sys.path.insert(0, os.getcwd())
    import bpy, bquad_remesher
    bquad_remesher.register()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_monkey_add()
    obj = bpy.context.active_object
    mod = obj.modifiers.new("s", "SUBSURF")
    mod.levels = 3
    bpy.ops.object.modifier_apply(modifier="s")
    s = bpy.context.scene.bquad
    s.target_faces = int(sys.argv[2])
    s.adaptive = float(os.environ["A"])
    from bquad_remesher import process
    orig = process.Job.__init__
    def patched(self, workdir, *a, **k):
        orig(self, workdir, *a, **k)
        print("JOBINFO", a[1:3], a[3:] and [str(x)[:80] for x in a[3:]], k, open(os.path.join(workdir, "job.json")).read(), "ENV", os.environ.get("BQUAD_TRACE_LOOSE"))
    process.Job.__init__ = patched
    bpy.ops.bquad.remesh()
    print("RESULT", len(bpy.context.active_object.data.polygons))
else:
    for target in (300,):
        for config in CONFIGS:
            env = dict(os.environ, **{k: str(v) for k, v in config.items()})
            out = subprocess.run([sys.executable, __file__, "one", str(target)],
                                 env=env, capture_output=True, text=True)
            line = [l for l in out.stdout.splitlines() if l.startswith("RESULT")]
            warn = [l[:300] for l in out.stdout.splitlines() if "folded" in l or "retry" in l or "Info" in l]
            print("\n".join("SWEEP " + l[:900] for l in out.stdout.splitlines() if "JOBINFO" in l)); print("SWEEP target", target, config,
                  line[-1] if line else "FAILED " + out.stderr[-200:], warn[-3:] , flush=True)
