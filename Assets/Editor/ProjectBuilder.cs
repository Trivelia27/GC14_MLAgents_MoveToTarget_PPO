using System.IO;
using Unity.InferenceEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

namespace GC14.EditorTools
{
    /// <summary>Builds the Praktikum 14 scene and player from code so the setup is reproducible.</summary>
    public static class ProjectBuilder
    {
        public const string ScenePath = "Assets/Scenes/MLAgents_MoveToTarget.unity";
        public const string ModelAPath = "Assets/Models/MoveToTarget_A.onnx";
        public const string ModelBPath = "Assets/Models/MoveToTarget_B.onnx";
        public const string PlayerPath = "Builds/MoveToTarget/MoveToTarget.exe";
        const string MatDir = "Assets/Materials";

        // ------------------------------------------------------------------ scene

        [MenuItem("GC14/1. Build Scene")]
        public static void BuildScene()
        {
            ConfigureProject();
            Directory.CreateDirectory("Assets/Scenes");
            Directory.CreateDirectory(MatDir);
            AssetDatabase.Refresh();

            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // ---------- lighting & atmosphere ----------
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.42f, 0.47f, 0.56f);
            RenderSettings.ambientEquatorColor = new Color(0.24f, 0.26f, 0.31f);
            RenderSettings.ambientGroundColor = new Color(0.07f, 0.08f, 0.1f);
            RenderSettings.skybox = null;
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.Linear;
            RenderSettings.fogColor = new Color(0.045f, 0.055f, 0.075f);
            RenderSettings.fogStartDistance = 30f;
            RenderSettings.fogEndDistance = 160f;

            var sun = new GameObject("Directional Light").AddComponent<Light>();
            sun.type = LightType.Directional;
            sun.intensity = 1.15f;
            sun.color = new Color(1f, 0.96f, 0.9f);
            sun.shadows = LightShadows.Soft;
            sun.shadowStrength = 0.7f;
            sun.transform.rotation = Quaternion.Euler(52f, -35f, 0f);

            var camGo = new GameObject("Main Camera");
            camGo.tag = "MainCamera";
            var camera = camGo.AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.045f, 0.055f, 0.075f);
            camera.fieldOfView = 45f;
            camera.nearClipPlane = 0.1f;
            camera.farClipPlane = 400f;
            camGo.AddComponent<AudioListener>();
            camGo.transform.SetPositionAndRotation(new Vector3(0f, 13.5f, -8.9f), Quaternion.Euler(55f, 0f, 0f));

            // ---------- materials ----------
            var groundMat = Mat("Ground", new Color(0.62f, 0.68f, 0.76f), 0.25f, GridTexture());
            groundMat.EnableKeyword("_EMISSION");
            groundMat.SetColor("_EmissionColor", Color.black); // ArenaFX flashes it per renderer
            groundMat.globalIlluminationFlags = MaterialGlobalIlluminationFlags.None;
            var sideMat = Mat("GroundSide", new Color(0.12f, 0.14f, 0.18f), 0.2f);
            var trimMat = Emissive("Trim", new Color(0.25f, 0.75f, 1f), 1.6f);
            var agentMat = Mat("Agent", new Color(0.18f, 0.5f, 0.98f), 0.8f);
            var visorMat = Emissive("Visor", new Color(0.55f, 0.95f, 1f), 2.2f);
            var orbMat = Emissive("TargetOrb", new Color(1f, 0.78f, 0.2f), 2.4f);
            var padMat = Emissive("TargetPad", new Color(0.3f, 0.95f, 0.55f), 1.2f);
            var fxMat = Unlit("FX");                                  // trail, particles, ripple, velocity arrow
            var dashMat = Unlit("ObsLine", DashTexture());

            // ---------- Training area: Ground + Agent + Target ----------
            var area = new GameObject("TrainingArea");

            var ground = GameObject.CreatePrimitive(PrimitiveType.Cube);
            ground.name = "Ground";
            ground.transform.SetParent(area.transform, false);
            ground.transform.localPosition = new Vector3(0f, -0.25f, 0f);
            ground.transform.localScale = new Vector3(10f, 0.5f, 10f);
            ground.GetComponent<Renderer>().sharedMaterial = groundMat;

            Visual(PrimitiveType.Cube, "Base", area.transform, new Vector3(0f, -0.9f, 0f), new Vector3(9.6f, 0.8f, 9.6f), sideMat);

            for (int i = 0; i < 4; i++)
            {
                bool alongX = i < 2;
                float s = i % 2 == 0 ? 1f : -1f;
                var trim = Visual(PrimitiveType.Cube, "EdgeTrim", area.transform,
                    alongX ? new Vector3(0f, -0.03f, 5f * s) : new Vector3(5f * s, -0.03f, 0f),
                    alongX ? new Vector3(10.08f, 0.07f, 0.07f) : new Vector3(0.07f, 0.07f, 10.08f), trimMat);
                trim.GetComponent<Renderer>().shadowCastingMode = ShadowCastingMode.Off;
            }

            // Target: the root keeps the same trigger sphere (radius 0.5) used during training; visuals are children.
            var target = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            target.name = "Target";
            target.transform.SetParent(area.transform, false);
            target.transform.localPosition = new Vector3(2f, 0.5f, 2f);
            target.GetComponent<SphereCollider>().isTrigger = true;
            target.GetComponent<MeshRenderer>().enabled = false;
            var pad = Visual(PrimitiveType.Cylinder, "Pad", target.transform, new Vector3(0f, -0.488f, 0f), new Vector3(1.3f, 0.012f, 1.3f), padMat);
            pad.GetComponent<Renderer>().shadowCastingMode = ShadowCastingMode.Off;
            var ripple = Visual(PrimitiveType.Cylinder, "Ripple", target.transform, new Vector3(0f, -0.484f, 0f), new Vector3(1.6f, 0.004f, 1.6f), fxMat);
            ripple.GetComponent<Renderer>().shadowCastingMode = ShadowCastingMode.Off;
            var orb = Visual(PrimitiveType.Sphere, "Orb", target.transform, new Vector3(0f, 0.25f, 0f), Vector3.one * 0.5f, orbMat);
            var tv = target.AddComponent<TargetVisual>();
            tv.orb = orb.transform;
            tv.pad = pad.transform;
            tv.ripple = ripple.GetComponent<Renderer>();

            // Agent: physics identical to the trained setup (0.8 m box, frictionless, damping 1.5, rotation locked).
            var agentGo = GameObject.CreatePrimitive(PrimitiveType.Cube);
            agentGo.name = "Agent";
            agentGo.transform.SetParent(area.transform, false);
            agentGo.transform.localPosition = new Vector3(-2f, 0.4f, -2f);
            agentGo.transform.localScale = Vector3.one * 0.8f;
            agentGo.GetComponent<Renderer>().sharedMaterial = agentMat;
            agentGo.GetComponent<BoxCollider>().sharedMaterial = NoFriction();

            var rb = agentGo.AddComponent<Rigidbody>();
            rb.mass = 1f;
            rb.linearDamping = 1.5f;
            rb.angularDamping = 0.05f;
            rb.constraints = RigidbodyConstraints.FreezeRotation;
            rb.interpolation = RigidbodyInterpolation.Interpolate;

            var agent = agentGo.AddComponent<MoveToTargetAgent>(); // also adds BehaviorParameters
            agent.target = target.transform;
            agent.MaxStep = 500;

            var bp = agentGo.GetComponent<BehaviorParameters>();
            bp.BehaviorName = RunController.BehaviorName;
            bp.BrainParameters.VectorObservationSize = 5;
            bp.BrainParameters.NumStackedVectorObservations = 1;
            bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(2);
            bp.BehaviorType = BehaviorType.Default;
            bp.Model = null;

            var requester = agentGo.AddComponent<DecisionRequester>();
            requester.DecisionPeriod = 5;
            requester.TakeActionsBetweenDecisions = true;

            // Agent visuals (no colliders): visor that faces the movement direction, trail, observation lines.
            var heading = new GameObject("Heading").transform;
            heading.SetParent(agentGo.transform, false);
            var visor = Visual(PrimitiveType.Cube, "Visor", heading, new Vector3(0f, 0.18f, 0.5f), new Vector3(0.62f, 0.16f, 0.1f), visorMat);
            visor.GetComponent<Renderer>().shadowCastingMode = ShadowCastingMode.Off;

            var trail = agentGo.AddComponent<TrailRenderer>();
            trail.time = 1.1f;
            trail.minVertexDistance = 0.08f;
            trail.widthCurve = new AnimationCurve(new Keyframe(0f, 0.32f), new Keyframe(1f, 0f));
            trail.colorGradient = Gradient2(new Color(0.4f, 0.85f, 1f), 0.55f, new Color(0.2f, 0.5f, 1f), 0f);
            trail.sharedMaterial = fxMat;
            trail.shadowCastingMode = ShadowCastingMode.Off;

            var toTarget = Line("ObsLine_ToTarget", agentGo.transform, dashMat, 0.07f, 0.07f, new Color(0.45f, 0.85f, 1f, 0.9f), new Color(0.45f, 0.85f, 1f, 0.9f));
            var velocity = Line("ObsLine_Velocity", agentGo.transform, fxMat, 0.14f, 0.02f, new Color(1f, 0.6f, 0.3f, 0.95f), new Color(1f, 0.75f, 0.35f, 0.95f));

            var av = agentGo.AddComponent<AgentVisual>();
            av.agent = agent;
            av.heading = heading;
            av.trail = trail;
            av.toTargetLine = toTarget;
            av.velocityLine = velocity;

            // Episode feedback: floor flash + particle bursts.
            var fx = area.AddComponent<ArenaFX>();
            fx.agent = agent;
            fx.ground = ground.GetComponent<Renderer>();
            fx.successBurst = Burst("SuccessBurst", area.transform, fxMat, new Color(0.35f, 1f, 0.55f), new Color(1f, 0.85f, 0.3f), 45, 0.6f);
            fx.fallBurst = Burst("FallBurst", area.transform, fxMat, new Color(1f, 0.3f, 0.25f), new Color(1f, 0.6f, 0.3f), 30, 1.2f);

            // ---------- parallel areas, run modes, camera, HUD ----------
            var replicator = new GameObject("AreaReplicator").AddComponent<AreaReplicator>();
            replicator.areaTemplate = area;

            var runner = new GameObject("RunController").AddComponent<RunController>();
            runner.modelA = AssetDatabase.LoadAssetAtPath<ModelAsset>(ModelAPath);
            runner.modelB = AssetDatabase.LoadAssetAtPath<ModelAsset>(ModelBPath);

            var rig = camGo.AddComponent<CameraRig>();
            rig.focus = agent;

            var hud = new GameObject("HUD").AddComponent<AgentHUD>();
            hud.agent = agent;
            hud.runner = runner;
            hud.cameraRig = rig;
            runner.hud = hud;

            EditorSceneManager.SaveScene(scene, ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
            AssetDatabase.SaveAssets();
            Debug.Log("[GC14] Scene built: " + ScenePath);
        }

        static void ConfigureProject()
        {
            PlayerSettings.companyName = "GC14";
            PlayerSettings.productName = "MoveToTarget";
            PlayerSettings.colorSpace = ColorSpace.Linear;
            PlayerSettings.runInBackground = true;
            PlayerSettings.visibleInBackground = true;
            PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
            PlayerSettings.defaultScreenWidth = 1280;
            PlayerSettings.defaultScreenHeight = 720;
            PlayerSettings.resizableWindow = true;
        }

        // ------------------------------------------------------------------ helpers

        static GameObject Visual(PrimitiveType type, string name, Transform parent, Vector3 pos, Vector3 scale, Material mat)
        {
            var go = GameObject.CreatePrimitive(type);
            go.name = name;
            Object.DestroyImmediate(go.GetComponent<Collider>());
            go.transform.SetParent(parent, false);
            go.transform.localPosition = pos;
            go.transform.localScale = scale;
            go.GetComponent<Renderer>().sharedMaterial = mat;
            return go;
        }

        static LineRenderer Line(string name, Transform parent, Material mat, float w0, float w1, Color c0, Color c1)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            var lr = go.AddComponent<LineRenderer>();
            lr.useWorldSpace = true;
            lr.positionCount = 2;
            lr.sharedMaterial = mat;
            lr.startWidth = w0;
            lr.endWidth = w1;
            lr.startColor = c0;
            lr.endColor = c1;
            lr.numCapVertices = 2;
            lr.alignment = LineAlignment.View;
            lr.textureMode = LineTextureMode.Tile;      // dashes repeat along the line (Sprites shader ignores tiling)
            lr.textureScale = new Vector2(0.25f, 1f);
            lr.shadowCastingMode = ShadowCastingMode.Off;
            lr.receiveShadows = false;
            lr.enabled = false;
            return lr;
        }

        static ParticleSystem Burst(string name, Transform parent, Material mat, Color a, Color b, short count, float gravity)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            var ps = go.AddComponent<ParticleSystem>();
            ps.Stop(true, ParticleSystemStopBehavior.StopEmittingAndClear);
            var main = ps.main;
            main.playOnAwake = false;
            main.loop = false;
            main.duration = 0.5f;
            main.startLifetime = new ParticleSystem.MinMaxCurve(0.5f, 0.95f);
            main.startSpeed = new ParticleSystem.MinMaxCurve(2f, 4.5f);
            main.startSize = new ParticleSystem.MinMaxCurve(0.07f, 0.16f);
            main.startColor = new ParticleSystem.MinMaxGradient(a, b);
            main.gravityModifier = gravity;
            main.simulationSpace = ParticleSystemSimulationSpace.World;
            main.maxParticles = 120;
            main.useUnscaledTime = true;
            var em = ps.emission;
            em.rateOverTime = 0f;
            em.SetBursts(new[] { new ParticleSystem.Burst(0f, count) });
            var shape = ps.shape;
            shape.shapeType = ParticleSystemShapeType.Sphere;
            shape.radius = 0.25f;
            var col = ps.colorOverLifetime;
            col.enabled = true;
            col.color = new ParticleSystem.MinMaxGradient(Gradient2(Color.white, 1f, Color.white, 0f));
            var size = ps.sizeOverLifetime;
            size.enabled = true;
            size.size = new ParticleSystem.MinMaxCurve(1f, new AnimationCurve(new Keyframe(0f, 1f), new Keyframe(1f, 0.2f)));
            var r = go.GetComponent<ParticleSystemRenderer>();
            r.sharedMaterial = mat;
            r.shadowCastingMode = ShadowCastingMode.Off;
            r.receiveShadows = false;
            return ps;
        }

        static Gradient Gradient2(Color c0, float a0, Color c1, float a1)
        {
            var g = new Gradient();
            g.SetKeys(new[] { new GradientColorKey(c0, 0f), new GradientColorKey(c1, 1f) },
                      new[] { new GradientAlphaKey(a0, 0f), new GradientAlphaKey(a1, 1f) });
            return g;
        }

        static Material Mat(string name, Color c, float smooth, Texture tex = null)
        {
            var m = new Material(Shader.Find("Standard"));
            m.color = c;
            m.SetFloat("_Glossiness", smooth);
            if (tex != null) m.mainTexture = tex;
            return Save(m, name);
        }

        static Material Emissive(string name, Color c, float intensity)
        {
            var m = new Material(Shader.Find("Standard"));
            m.color = c * 0.6f;
            m.EnableKeyword("_EMISSION");
            m.SetColor("_EmissionColor", c * intensity);
            m.globalIlluminationFlags = MaterialGlobalIlluminationFlags.None;
            m.SetFloat("_Glossiness", 0.6f);
            return Save(m, name);
        }

        static Material Unlit(string name, Texture tex = null)
        {
            var m = new Material(Shader.Find("Sprites/Default")) { color = Color.white };
            if (tex != null) m.mainTexture = tex;
            return Save(m, name);
        }

        static Material Save(Material m, string name)
        {
            string path = $"{MatDir}/{name}.mat";
            AssetDatabase.DeleteAsset(path);
            AssetDatabase.CreateAsset(m, path);
            return m;
        }

        static PhysicsMaterial NoFriction()
        {
            const string path = MatDir + "/AgentNoFriction.physicMaterial";
            var pm = AssetDatabase.LoadAssetAtPath<PhysicsMaterial>(path);
            if (pm == null)
            {
                pm = new PhysicsMaterial("AgentNoFriction");
                AssetDatabase.CreateAsset(pm, path);
            }
            pm.staticFriction = 0f;
            pm.dynamicFriction = 0f;
            pm.frictionCombine = PhysicsMaterialCombine.Minimum;
            pm.bounciness = 0f;
            EditorUtility.SetDirty(pm);
            return pm;
        }

        static Texture2D GridTexture()
        {
            const int N = 1000; // 10 m -> 100 px per metre
            string path = MatDir + "/GroundGrid.png";
            var tex = new Texture2D(N, N, TextureFormat.RGB24, false);
            var px = new Color32[N * N];
            var baseC = new Color32(46, 54, 66, 255);
            var minor = new Color32(62, 72, 86, 255);
            var major = new Color32(84, 98, 116, 255);
            var edge = new Color32(70, 160, 210, 255);
            for (int y = 0; y < N; y++)
                for (int x = 0; x < N; x++)
                {
                    var c = baseC;
                    int mx = x % 100, my = y % 100;
                    if (mx < 2 || my < 2 || mx > 97 || my > 97) c = minor;
                    if (x % 500 < 3 || y % 500 < 3) c = major;
                    if (x < 8 || y < 8 || x >= N - 8 || y >= N - 8) c = edge;
                    int h = ((x * 73856093) ^ (y * 19349663)) & 7; // subtle noise
                    c.r = (byte)Mathf.Clamp(c.r + h - 3, 0, 255);
                    c.g = (byte)Mathf.Clamp(c.g + h - 3, 0, 255);
                    c.b = (byte)Mathf.Clamp(c.b + h - 3, 0, 255);
                    px[y * N + x] = c;
                }
            return SaveTexture(tex, px, path, TextureWrapMode.Clamp);
        }

        static Texture2D DashTexture()
        {
            const int W = 32, H = 4;
            var tex = new Texture2D(W, H, TextureFormat.RGBA32, false);
            var px = new Color32[W * H];
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    px[y * W + x] = x < W / 2 ? new Color32(255, 255, 255, 255) : new Color32(255, 255, 255, 0);
            return SaveTexture(tex, px, MatDir + "/Dash.png", TextureWrapMode.Repeat);
        }

        static Texture2D SaveTexture(Texture2D tex, Color32[] px, string path, TextureWrapMode wrap)
        {
            tex.SetPixels32(px);
            File.WriteAllBytes(path, tex.EncodeToPNG());
            Object.DestroyImmediate(tex);
            AssetDatabase.ImportAsset(path);
            var imp = (TextureImporter)AssetImporter.GetAtPath(path);
            imp.mipmapEnabled = true;
            imp.anisoLevel = 8;
            imp.wrapMode = wrap;
            imp.alphaIsTransparency = true;
            imp.SaveAndReimport();
            return AssetDatabase.LoadAssetAtPath<Texture2D>(path);
        }

        // ------------------------------------------------------------------ modes

        [MenuItem("GC14/Mode/Default (Training dengan mlagents-learn)")]
        public static void ModeDefault() => SetMode(BehaviorType.Default, null);

        [MenuItem("GC14/Mode/Heuristic Only (keyboard)")]
        public static void ModeHeuristic() => SetMode(BehaviorType.HeuristicOnly, null);

        [MenuItem("GC14/Mode/Inference Only - Model A (Baseline)")]
        public static void ModeInferenceA() => SetMode(BehaviorType.InferenceOnly, ModelAPath);

        [MenuItem("GC14/Mode/Inference Only - Model B (Decision Period 10)")]
        public static void ModeInferenceB() => SetMode(BehaviorType.InferenceOnly, ModelBPath);

        static void SetMode(BehaviorType type, string modelPath)
        {
            if (EditorApplication.isPlaying) { Debug.LogWarning("[GC14] Stop Play mode first."); return; }
            var scene = EditorSceneManager.OpenScene(ScenePath);
            var agent = Object.FindFirstObjectByType<MoveToTargetAgent>();
            var bp = agent.GetComponent<BehaviorParameters>();
            ModelAsset model = modelPath != null ? AssetDatabase.LoadAssetAtPath<ModelAsset>(modelPath) : null;
            if (modelPath != null && model == null) { Debug.LogError("[GC14] Model not found: " + modelPath); return; }
            bp.BehaviorType = type;
            bp.Model = model;
            EditorUtility.SetDirty(bp);
            // Model B was trained with Decision Period 10; everything else uses 5 (training reads it from the YAML anyway).
            var requester = agent.GetComponent<DecisionRequester>();
            requester.DecisionPeriod = modelPath == ModelBPath ? 10 : 5;
            EditorUtility.SetDirty(requester);
            AssignModels();
            EditorSceneManager.SaveScene(scene);
            Selection.activeGameObject = agent.gameObject;
            Debug.Log($"[GC14] Behavior Type = {type}, Model = {(model != null ? model.name : "none")}");
        }

        [MenuItem("GC14/Assign Trained Models")]
        public static void AssignModels()
        {
            AssetDatabase.Refresh();
            var scene = EditorSceneManager.GetActiveScene();
            if (scene.path != ScenePath) scene = EditorSceneManager.OpenScene(ScenePath);
            var runner = Object.FindFirstObjectByType<RunController>();
            runner.modelA = AssetDatabase.LoadAssetAtPath<ModelAsset>(ModelAPath);
            runner.modelB = AssetDatabase.LoadAssetAtPath<ModelAsset>(ModelBPath);
            EditorUtility.SetDirty(runner);
            EditorSceneManager.SaveScene(scene);
            Debug.Log($"[GC14] Models assigned: A={(runner.modelA != null)} B={(runner.modelB != null)}");
        }

        // ------------------------------------------------------------------ player

        [MenuItem("GC14/2. Build Player (training & evaluasi)")]
        public static bool BuildPlayer()
        {
            ConfigureProject();
            Directory.CreateDirectory(Path.GetDirectoryName(PlayerPath));
            var report = BuildPipeline.BuildPlayer(new[] { ScenePath }, PlayerPath, BuildTarget.StandaloneWindows64, BuildOptions.None);
            bool ok = report.summary.result == BuildResult.Succeeded;
            Debug.Log($"[GC14] Player build {(ok ? "succeeded" : "FAILED")}: {PlayerPath}");
            return ok;
        }

        // ------------------------------------------------------------------ batch entry points

        /// <summary>-executeMethod GC14.EditorTools.ProjectBuilder.BuildAllBatch</summary>
        public static void BuildAllBatch()
        {
            BuildScene();
            EditorApplication.Exit(BuildPlayer() ? 0 : 1);
        }

        /// <summary>After training: import .onnx, assign them, rebuild the player for evaluation.</summary>
        public static void AssignModelsAndBuildBatch()
        {
            AssignModels();
            EditorApplication.Exit(BuildPlayer() ? 0 : 1);
        }
    }
}
