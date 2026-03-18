import os, time
import numpy as np
from multiprocessing.shared_memory import SharedMemory


import os, csv, time
from dataclasses import dataclass, field

# ----------------------- DIRECTORY-----------------------

RUN_ID    = 4052
OUT_DIR = f"/home/quadro/Desktop/case_exp_dir/{RUN_ID}"
SCENE_DIR = '/home/quadro/Desktop/Eng1Building23Floor5/CASE/floormap_2ndfloor_enclosed.xml'



def _now_str():
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())

@dataclass
class PerfCSV:
    out_dir: str
    prefix: str
    header: list
    flush_every: int = 200
    path: str = field(init=False)
    _f: any = field(init=False, default=None)
    _w: any = field(init=False, default=None)
    _n: int = field(init=False, default=0)

    def __post_init__(self):
        os.makedirs(self.out_dir, exist_ok=True)
        self.path = os.path.join(self.out_dir, f"{self.prefix}_{_now_str()}.csv")
        self._f = open(self.path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(self.header)
        self._f.flush()
        print(f"[PerfCSV] logging -> {self.path}")

    def row(self, values):
        self._w.writerow(values)
        self._n += 1
        if (self._n % self.flush_every) == 0:
            self._f.flush()

    def close(self):
        try:
            if self._f:
                self._f.flush()
                self._f.close()
        except Exception:
            pass

# ---------------- GPU/TF ----------------
gpu_num = 1
os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_num)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"

from sionna.rt import load_scene, Transmitter, Receiver, PlanarArray, PathSolver
from einops import rearrange

# ----------------------- ARRAY GEOMETRY (REAL Nr/Nt) -----------------------
RX_ROW = 1
RX_COL = 1
TX_ROW = 1
TX_COL = 1
# --------------------------------------------------------------------------

# ----------------------- MAXIMA (MUST MATCH ISAAC) -------------------------
ROBOT_MAX = 1
RX_MAX    = 4      # max Nr (Nr = RX_ROW*RX_COL must be <= RX_MAX)
INFRA_MAX = 1
TX_MAX    = 4       # max Nt (Nt = TX_ROW*TX_COL must be <= TX_MAX)
P_MAX     = 300
D_MAX     = 10
# --------------------------------------------------------------------------

Nr_ARRAY = int(RX_ROW * RX_COL)
Nt_ARRAY = int(TX_ROW * TX_COL)
if Nr_ARRAY > RX_MAX:
    raise RuntimeError(f"Nr_ARRAY={Nr_ARRAY} exceeds RX_MAX={RX_MAX}")
if Nt_ARRAY > TX_MAX:
    raise RuntimeError(f"Nt_ARRAY={Nt_ARRAY} exceeds TX_MAX={TX_MAX}")

# ------------------------ SHM NAMES (MUST MATCH ISAAC) ---------------------
POSE_SEQ_NAME   = "rfdt_pose_seq"        # int64[1]
POSE_SHAPE_NAME = "rfdt_pose_shape"      # int32[1] : (R,)
RX_LOC_NAME     = "rfdt_rx_loc"          # float32[ROBOT_MAX,3]

TX_SEQ_NAME     = "rfdt_tx_seq"          # int64[1]
TX_SHAPE_NAME   = "rfdt_tx_shape"        # int32[1] : (I,)
TX_LOC_NAME     = "rfdt_tx_loc"          # float32[INFRA_MAX,3]

RF_SEQ_NAME     = "rfdt_rf_seq"          # int64[1]
RF_SHAPE_NAME   = "rfdt_rf_shape"        # int32[6] : (R, Nr, I, Nt, P, D)

AABS_NAME       = "rfdt_a_abs"           # float32[ROBOT_MAX,RX_MAX,INFRA_MAX,TX_MAX,P_MAX]
MASK_NAME       = "rfdt_mask"            # uint8  [ROBOT_MAX,RX_MAX,INFRA_MAX,TX_MAX,P_MAX]
VERT_NAME       = "rfdt_vertices"        # float32[ROBOT_MAX,RX_MAX,INFRA_MAX,TX_MAX,P_MAX,D_MAX,3]
OBJ_NAME        = "rfdt_obj"             # Int32 [ROBOT_MAX,RX_MAX,INFRA_MAX,TX_MAX,P_MAX,D_MAX]

# --------------------------------------------------------------------------

DTYPE_SEQ = np.int64
DTYPE_I32 = np.int32
DTYPE_F32 = np.float32
DTYPE_U8  = np.uint8


def attach(name: str, shape, dtype, timeout_s=30.0):
    """Attach and (optionally) unregister from resource_tracker to reduce leak warnings."""
    t0 = time.time()
    while True:
        try:
            shm = SharedMemory(name=name, create=False)
            arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
            return shm, arr
        except FileNotFoundError:
            if time.time() - t0 > timeout_s:
                raise RuntimeError(f"SHM '{name}' not found after {timeout_s}s. Start Isaac first.")
            time.sleep(0.05)


def attach_all():
    pose_seq_shm, pose_seq = attach(POSE_SEQ_NAME, (1,), DTYPE_SEQ)
    pose_shape_shm, pose_shape = attach(POSE_SHAPE_NAME, (1,), DTYPE_I32)
    rx_shm, rx_loc = attach(RX_LOC_NAME, (ROBOT_MAX, 3), DTYPE_F32)

    tx_seq_shm, tx_seq = attach(TX_SEQ_NAME, (1,), DTYPE_SEQ)
    tx_shape_shm, tx_shape = attach(TX_SHAPE_NAME, (1,), DTYPE_I32)
    tx_shm, tx_loc = attach(TX_LOC_NAME, (INFRA_MAX, 3), DTYPE_F32)

    rf_seq_shm, rf_seq = attach(RF_SEQ_NAME, (1,), DTYPE_SEQ)
    rf_shape_shm, rf_shape = attach(RF_SHAPE_NAME, (6,), DTYPE_I32)

    aabs_shm, a_abs = attach(AABS_NAME, (ROBOT_MAX, RX_MAX, INFRA_MAX, TX_MAX, P_MAX), DTYPE_F32)
    mask_shm, mask = attach(MASK_NAME, (ROBOT_MAX, RX_MAX, INFRA_MAX, TX_MAX, P_MAX), DTYPE_U8)
    vert_shm, vertices = attach(VERT_NAME, (ROBOT_MAX, RX_MAX, INFRA_MAX, TX_MAX, P_MAX, D_MAX, 3), DTYPE_F32)
    obj_shm, objects = attach(OBJ_NAME, (ROBOT_MAX, RX_MAX, INFRA_MAX, TX_MAX, P_MAX, D_MAX), DTYPE_I32)


    return dict(
        pose_seq_shm=pose_seq_shm, pose_seq=pose_seq,
        pose_shape_shm=pose_shape_shm, pose_shape=pose_shape,
        rx_shm=rx_shm, rx_loc=rx_loc,

        tx_seq_shm=tx_seq_shm, tx_seq=tx_seq,
        tx_shape_shm=tx_shape_shm, tx_shape=tx_shape,
        tx_shm=tx_shm, tx_loc=tx_loc,

        rf_seq_shm=rf_seq_shm, rf_seq=rf_seq,
        rf_shape_shm=rf_shape_shm, rf_shape=rf_shape,

        aabs_shm=aabs_shm, a_abs=a_abs,
        mask_shm=mask_shm, mask=mask,
        vert_shm=vert_shm, vertices=vertices,
        obj_shm=obj_shm, objects=objects,

    )


def snapshot_consistent(seq_arr, read_fn, max_tries=8, sleep_s=0.0005):
    """Read seq -> payload -> seq and accept only if seq didn't change."""
    last = int(seq_arr[0])
    for _ in range(max_tries):
        s1 = int(seq_arr[0])
        data = read_fn()
        s2 = int(seq_arr[0])
        last = s2
        if s1 == s2:
            return s2, data
        time.sleep(sleep_s)
    return last, data


# ----------------------- Sionna scene init -----------------------
scene = load_scene(SCENE_DIR)
scene.frequency = 24e8

scene.tx_array = PlanarArray(
    num_rows=TX_ROW, num_cols=TX_COL,
    vertical_spacing=0.5, horizontal_spacing=0.5,
    pattern="iso", polarization="V"
)
scene.rx_array = PlanarArray(
    num_rows=RX_ROW, num_cols=RX_COL,
    vertical_spacing=0.5, horizontal_spacing=0.5,
    pattern="iso", polarization="V"
)

p_solver = PathSolver()


def _add_nodes(rx_pose_R3: np.ndarray, tx_pose_I3: np.ndarray):
    """One Receiver per robot anchor, one Transmitter per infra anchor.
    Nr/Nt are handled by PlanarArray (NOT by spawning multiple objects).
    """
    R, _ = rx_pose_R3.shape
    I, _ = tx_pose_I3.shape

    rx_names = []
    tx_names = []

    for i in range(I):
        name = f"tx_{i}"
        tx = Transmitter(name=name, position=tx_pose_I3[i], orientation=[0.0, 0.0, 0.0])
        scene.add(tx)
        tx_names.append(name)

    for r in range(R):
        name = f"rx_{r}"
        rx = Receiver(name=name, position=rx_pose_R3[r], orientation=[0.0, 0.0, 0.0])
        scene.add(rx)
        rx_names.append(name)

    return rx_names, tx_names


def _remove_nodes(rx_names, tx_names):
    for n in rx_names:
        try:
            scene.remove(n)
        except Exception:
            pass
    for n in tx_names:
        try:
            scene.remove(n)
        except Exception:
            pass
    try:
        scene.remove("paths")
    except Exception:
        pass


def calculate_paths(rx_pose_R3: np.ndarray, tx_pose_I3: np.ndarray, max_depth=15):

    """
    Returns:
      a_abs:    [R, Nr, I, Nt, P]
      mask:     [R, Nr, I, Nt, P]        uint8
      vertices: [R, Nr, I, Nt, P, D, 3]  float32
    """
    R, _ = rx_pose_R3.shape
    I, _ = tx_pose_I3.shape

    rx_names, tx_names = _add_nodes(rx_pose_R3, tx_pose_I3)

    paths = p_solver(
        scene=scene,
        max_depth=max_depth,
        max_num_paths_per_src=600000,
        los=True,
        specular_reflection=True,
        diffuse_reflection=False,
        refraction=False,
        diffraction=False,
        edge_diffraction=False,
        diffraction_lit_region=False,
        synthetic_array=False,
        seed=41,
    )

    # a:  [R, Nr, I, Nt, P, S]  (S often 1)
    # valid: [R, Nr, I, Nt, P]
    a, _tau = paths.cir(normalize_delays=False, out_type="numpy")
    a = a[:, :, :, :, :, 0].astype(np.float32)
    a_abs = np.abs(a)
    valid = paths.valid.numpy()
    # vertices: [D, R, Nr, I, Nt, P, 3]
    vertices = paths.vertices.numpy()

    mask = valid.astype(np.uint8)  # already [R, Nr, I, Nt, P]

    # vertices: [D, R, Nr, I, Nt, P, 3] -> [R, Nr, I, Nt, P, D, 3]
    vert = rearrange(vertices, 'd r nr i nt p c -> r nr i nt p d c').astype(np.float32)
    objects = rearrange(paths.objects.numpy(), 'd r a t b p -> r a t b p d').astype(np.int32)


    # Truncate to maxima
    P = int(min(a_abs.shape[4], P_MAX))
    D = int(min(vert.shape[5], D_MAX))
    a_abs = a_abs[:, :, :, :, :P]
    mask  = mask[:, :, :, :, :P]
    vert  = vert[:, :, :, :, :P, :D, :]
    objects = objects[:, :, :, :, :P, :D]

    _remove_nodes(rx_names, tx_names)
    return a_abs, mask, vert, objects, P, D


# ----------------------- Main loop -----------------------
shm = attach_all()

##### LOGGING
perf_dir = "/home/quadro/Desktop/case_exp_dir"
perf = PerfCSV(
    out_dir=perf_dir,
    prefix="sionna",
    header=[
        "t_wall_s","update",
        "pose_seq","rf_seq",
        "R","Nr","I","Nt","P","D",
        "compute_ms","shm_write_ms","total_ms",
        "mask_sum","a_abs_max"
    ],
    flush_every=50
)
t0_wall = time.perf_counter()
n = 0


handles = [shm[k] for k in [
    "pose_seq_shm","pose_shape_shm","rx_shm",
    "tx_seq_shm","tx_shape_shm","tx_shm",
    "rf_seq_shm","rf_shape_shm","aabs_shm","mask_shm","vert_shm", "obj_shm"
]]

last_pose_seq = int(shm["pose_seq"][0])
print(f"[RF Worker] attached. pose_seq={last_pose_seq}")

n = 0
t_start = time.perf_counter()

try:
    while True:
        cur = int(shm["pose_seq"][0])
        if cur == last_pose_seq:
            time.sleep(0.0001)
            continue

        # Snapshot inputs (pose_seq is the main "clock"; tx is typically quasi-static)
        def _read_inputs():
            R = int(shm["pose_shape"][0])
            I = int(shm["tx_shape"][0])

            rx = shm["rx_loc"][:R, :].copy()  # [R,3]
            tx = shm["tx_loc"][:I, :].copy()  # [I,3]
            return R, I, rx, tx

        pose_seq2, (R, I, rx_pose, tx_pose) = snapshot_consistent(shm["pose_seq"], _read_inputs)
        last_pose_seq = pose_seq2

        if R == 0 or I == 0:
            continue

        if R > ROBOT_MAX or I > INFRA_MAX:
            print(f"[RF Worker] ERROR: exceed maxima: R={R}/{ROBOT_MAX}, I={I}/{INFRA_MAX}")
            continue

        # Compute RF
        t_loop0 = time.perf_counter()

        # --- compute ---
        t1 = time.perf_counter()

        a_abs, mask, vertices, objects, P, D = calculate_paths(rx_pose, tx_pose, max_depth=15)
        t2 = time.perf_counter()

        # Validate returned antenna counts vs array geometry
        Nr = int(a_abs.shape[1])
        Nt = int(a_abs.shape[3])
        if Nr > RX_MAX or Nt > TX_MAX:
            print(f"[RF Worker] ERROR: Nr/Nt exceed maxima: Nr={Nr}/{RX_MAX}, Nt={Nt}/{TX_MAX}")
            continue
        ### LOGGING
        mask_sum = int(mask.sum())
        a_abs_max = float(a_abs.max()) if a_abs.size else 0.0
        # Clear then write valid slice
        t3 = time.perf_counter()

        shm["a_abs"][:] = 0.0
        shm["mask"][:] = 0
        shm["vertices"][:] = 0.0

        shm["a_abs"][:R, :Nr, :I, :Nt, :P] = a_abs
        shm["mask"][:R, :Nr, :I, :Nt, :P] = mask
        shm["vertices"][:R, :Nr, :I, :Nt, :P, :D, :] = vertices
        shm["objects"][:R, :Nr, :I, :Nt, :P, :D] = objects


        shm["rf_shape"][:] = (R, Nr, I, Nt, P, D)
        shm["rf_seq"][0] = last_pose_seq  # commit last

        n += 1
        t4 = time.perf_counter()

        ### LOGGING
        t_wall_s = t4 - t0_wall
        perf.row([
            f"{t_wall_s:.6f}", n,
            int(last_pose_seq), int(shm["rf_seq"][0]),
            int(R), int(Nr), int(I), int(Nt), int(P), int(D),
            f"{(t2 - t1) * 1000.0:.3f}", f"{(t4 - t3) * 1000.0:.3f}", f"{(t4 - t_loop0) * 1000.0:.3f}",
            mask_sum, f"{a_abs_max:.6e}",
        ])

finally:
    # Attacher should only close (NOT unlink)
    for h in handles:
        try:
            h.close()
        except Exception:
            pass
    print("[RF Worker] SHM closed.")
    try:
        perf.close()
    except Exception:
        pass