# Copyright (c) 2020-2023, NVIDIA CORPORATION. All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto. Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#

import omni
from omni.isaac.examples.base_sample import BaseSample
import numpy as np
from omni.isaac.core.objects import DynamicCuboid
from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core.prims import XFormPrim

from omni.isaac.debug_draw import _debug_draw
import pickle
import os
import time

from collections import deque
import os, csv, time
from dataclasses import dataclass, field
import os, uuid


###############
###############
# rfdt_shm.py (UPDATED for infra Tx)
import time
import numpy as np
from multiprocessing.shared_memory import SharedMemory

# ----------------------- DIRECTORY-----------------------

RUN_ID    = 4052
OUT_DIR = f"/home/quadro/Desktop/case_exp_dir/{RUN_ID}"
USD_DIR = f"/home/quadro/Desktop/Eng1Building23Floor5/environment_and_robot.usd"



# ----------------------- MAXIMA -----------------------
ROBOT_MAX = 1
RX_MAX    = 4
INFRA_MAX = 1
TX_MAX    = 4
P_MAX     = 300
D_MAX     = 10

CADENCE   = 2

# -----------------------------------------------------

# ------------------------ NAMES -----------------------
POSE_SEQ_NAME   = "rfdt_pose_seq"        # int64[1]
POSE_SHAPE_NAME = "rfdt_pose_shape"      # int32[1] : [R]
RX_LOC_NAME     = "rfdt_rx_loc"          # float32[ROBOT_MAX,3]

TX_SEQ_NAME     = "rfdt_tx_seq"          # int64[1]
TX_SHAPE_NAME   = "rfdt_tx_shape"        # int32[1] : [I]
TX_LOC_NAME     = "rfdt_tx_loc"          # float32[INFRA_MAX,3]

RF_SEQ_NAME     = "rfdt_rf_seq"          # int64[1]
RF_SHAPE_NAME   = "rfdt_rf_shape"        # int32[6] : [R, Nr, I, Nt, P, D]

AABS_NAME       = "rfdt_a_abs"           # float32[ROBOT_MAX,RX_MAX,INFRA_MAX,TX_MAX,P_MAX]
MASK_NAME       = "rfdt_mask"            # uint8  [ROBOT_MAX,RX_MAX,INFRA_MAX,TX_MAX,P_MAX]
VERT_NAME       = "rfdt_vertices"        # float32[ROBOT_MAX,RX_MAX,INFRA_MAX,TX_MAX,P_MAX,D_MAX,3]
OBJ_NAME        = "rfdt_obj"             # Int32[ROBOT_MAX,RX_MAX,INFRA_MAX,TX_MAX,P_MAX,D_MAX]

# -----------------------------------------------------

DTYPE_SEQ = np.int64
DTYPE_I32 = np.int32
DTYPE_F32 = np.float32
DTYPE_U8  = np.uint8

def _nbytes(shape, dtype):
    return int(np.prod(shape)) * np.dtype(dtype).itemsize

def create(name: str, shape, dtype):
    shm = SharedMemory(name=name, create=True, size=_nbytes(shape, dtype))
    arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    return shm, arr

def attach(name: str, shape, dtype, timeout_s=10.0):
    t0 = time.time()
    while True:
        try:
            shm = SharedMemory(name=name, create=False)
            arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
            return shm, arr
        except FileNotFoundError:
            if time.time() - t0 > timeout_s:
                raise RuntimeError(f"SHM '{name}' not found after {timeout_s}s")
            time.sleep(0.05)

def allocate_all():
    # Isaac (creator)
    pose_seq_shm, pose_seq = create(POSE_SEQ_NAME, (1,), DTYPE_SEQ)
    pose_shape_shm, pose_shape = create(POSE_SHAPE_NAME, (1,), DTYPE_I32)
    rx_shm, rx_loc = create(RX_LOC_NAME, (ROBOT_MAX, 3), DTYPE_F32)

    tx_seq_shm, tx_seq = create(TX_SEQ_NAME, (1,), DTYPE_SEQ)
    tx_shape_shm, tx_shape = create(TX_SHAPE_NAME, (1,), DTYPE_I32)
    tx_shm, tx_loc = create(TX_LOC_NAME, (INFRA_MAX, 3), DTYPE_F32)

    rf_seq_shm, rf_seq = create(RF_SEQ_NAME, (1,), DTYPE_SEQ)
    rf_shape_shm, rf_shape = create(RF_SHAPE_NAME, (6,), DTYPE_I32)

    aabs_shm, a_abs = create(AABS_NAME, (ROBOT_MAX, RX_MAX, INFRA_MAX, TX_MAX, P_MAX), DTYPE_F32)
    mask_shm, mask = create(MASK_NAME, (ROBOT_MAX, RX_MAX, INFRA_MAX, TX_MAX, P_MAX), DTYPE_U8)
    vert_shm, vertices = create(VERT_NAME, (ROBOT_MAX, RX_MAX, INFRA_MAX, TX_MAX, P_MAX, D_MAX, 3), DTYPE_F32)
    obj_shm, objects = create(OBJ_NAME, (ROBOT_MAX, RX_MAX, INFRA_MAX, TX_MAX, P_MAX, D_MAX), DTYPE_I32)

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

def cleanup_stale_shm_names():
    names = [
        POSE_SEQ_NAME, POSE_SHAPE_NAME, RX_LOC_NAME,
        TX_SEQ_NAME, TX_SHAPE_NAME, TX_LOC_NAME,
        RF_SEQ_NAME, RF_SHAPE_NAME, AABS_NAME, MASK_NAME, VERT_NAME, OBJ_NAME
    ]
    for name in names:
        try:
            shm = SharedMemory(name=name, create=False)
            shm.unlink()
            shm.close()
            print(f"[Isaac] Unlinked stale SHM: {name}")
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"[Isaac] Could not unlink {name}: {e}")
#######################################


class CASERTV1(BaseSample):
    '''
    This version uses EM database in block form.
    '''
    def __init__(self) -> None:
        super().__init__()
        self.draw = _debug_draw.acquire_debug_draw_interface()


        self._last_rf = None
        self._timeout_ms = 30  # start with 30–100ms; tune later
        self._step_id = 0
        self._awaiting = False
        self._last_rep = None

        self._rf_every_k_steps = CADENCE


        self.tx_pose = np.asarray([[25., 15., .5]], dtype=np.float32) # Infra, numtx, 3

        ## Logging start
        os.makedirs(OUT_DIR, exist_ok=True)

        self._isaac_log = CSVLogger(
            path=os.path.join(OUT_DIR, "isaac_steps.csv"),
            fieldnames=[
                "t_ns", "step_idx",
                "pose_seq", "rf_seq", "lag_steps",
                "step_wall_ms", "sim_dt_s", "rtf"
            ],
            flush_every=50
        )
        self._step_idx = 0
        ## Logging end

        self.rx_pose = None

    def setup_scene(self):
        world = self.get_world()
        add_reference_to_stage(usd_path=USD_DIR,
                               prim_path='/World')
        world.scene.add(XFormPrim(prim_path='/World/robot_urdf/robot_assembly/scout_mini/base_footprint', name='scout1'))

        # Extend here for multi-robot
        # world.scene.add(XFormPrim(prim_path='/World/robot_urdf_01/robot_assembly/scout_mini/base_footprint', name='scout2'))

        return

    async def setup_post_load(self):
        self._world = self.get_world()

        # Extend here for multi-robot
        self._cube1 = self._world.scene.get_object("scout1")

        dt = float(self._world.get_physics_dt())
        print("[Isaac] physics_dt =", dt, "s  =>", 1.0 / dt, "Hz")
        save_config(OUT_DIR, 'config_isaac.json', RunConfig(
            run_id=str(RUN_ID),
            scene="environment_and_robot_noceiling.usd",
            frequency_hz=-1.0,  # set in Sionna config, keep -1 here
            robots_R=1,
            infra_I=int(self.tx_pose.shape[0]),
            rx_rows=-1, rx_cols=-1, tx_rows=-1, tx_cols=-1,  # set in Sionna config
            Nr=-1, Nt=-1,  # set in Sionna config
            max_depth=-1, max_num_paths_per_src=-1,
            los=True,
            specular_reflection=True,
            diffuse_reflection=False,
            sim_dt=float(self._world.get_physics_dt()),
            cadence_k=self._rf_every_k_steps
        ))

        # cleanup during dev reload cycles
        try:
            self.shm = allocate_all()
        except FileExistsError:
            # only if you are sure no worker is attached anymore
            cleanup_stale_shm_names()
            self.shm = allocate_all()

        print("[Isaac] SHM created OK")

        # ---------------- Init headers ----------------
        self.shm["pose_seq"][0] = 0
        self.shm["pose_shape"][:] = (0,)  # (R,)

        self.shm["tx_seq"][0] = 0
        self.shm["tx_shape"][:] = (0,)  # (I,)

        self.shm["rf_seq"][0] = 0
        self.shm["rf_shape"][:] = (0, 0, 0, 0, 0, 0)  # (R, Nr, I, Nt, P, D)

        self.shm["rx_loc"][:] = 0.0
        self.shm["tx_loc"][:] = 0.0
        self.shm["a_abs"][:] = 0.0
        self.shm["mask"][:] = 0
        self.shm["vertices"][:] = 0.0
        self.shm["objects"][:] = -1

        # ---------------- Infrastructure Tx (I=1, Nt=1) ----------------
        I = int(self.tx_pose.shape[0])
        if I > INFRA_MAX:
            raise RuntimeError(f"Infra exceeds INFRA_MAX: {I}/{INFRA_MAX}")

        self.shm["tx_loc"][:] = 0.0
        self.shm["tx_loc"][:I, :] = self.tx_pose
        self.shm["tx_shape"][:] = (I,)
        self.shm["tx_seq"][0] += 1

        # cadence
        self._step = 0

        self._world.add_physics_callback("sim_step", callback_fn=self.simulate_paths)
        return

    def simulate_paths(self, step_size):
        t0 = wall_s()

        ####################################################################################
        # Extend Here for Multi-Robot
        robot_position1, _ = self._cube1.get_world_pose()
        x1, y1 = np.round(robot_position1[:2], 3)
        rx_pose = np.asarray([[x1, y1, 0.43]], dtype=np.float32) # numrobot, numrx, 3
        self.rx_pose = rx_pose

        # Send
        if (self._step % self._rf_every_k_steps) == 0:
            R = int(rx_pose.shape[0])
            if R > ROBOT_MAX:
                print(f"[SHM] ERROR: R exceeds ROBOT_MAX: {R}/{ROBOT_MAX}")
                return

            self.shm["rx_loc"][:] = 0.0
            self.shm["rx_loc"][:R, :] = rx_pose

            self.shm["pose_shape"][:] = (R,)
            self.shm["pose_seq"][0] += 1

        # ----------------- READ LATEST RF (non-blocking) -----------------
        R, Nr, I, Nt, P, D = self.shm["rf_shape"].copy()
        R = int(R)
        Nr = int(Nr)
        I = int(I)
        Nt = int(Nt)
        P = int(P)
        D = int(D)

        if R == 0 or Nr == 0 or I == 0 or Nt == 0 or P == 0 or D == 0:
            return

        a_abs = self.shm["a_abs"][:R, :Nr, :I, :Nt, :P].copy()
        mask = self.shm["mask"][:R, :Nr, :I, :Nt, :P].copy().astype(bool)
        vertices = self.shm["vertices"][:R, :Nr, :I, :Nt, :P, :D, :].copy()
        objects = self.shm["objects"][:R, :Nr, :I, :Nt, :P, :D].copy()


        self._last_aabs = a_abs
        self._last_mask = mask
        self._last_vertices = vertices
        self._last_objects = objects
        self._robot_pose = rx_pose

        self.run(int(R), int(I))
        self._step += 1

        ## Logging Start
        pose_seq = int(self.shm["pose_seq"][0])
        rf_seq = int(self.shm["rf_seq"][0])
        lag = pose_seq - rf_seq

        # RTF: sim_dt / wall_dt
        t1 = wall_s()
        step_wall = (t1 - t0)
        rtf = (float(step_size) / step_wall) if step_wall > 0 else 0.0

        self._isaac_log.log({
            "t_ns": now_ns(),
            "step_idx": int(self._step_idx),
            "pose_seq": pose_seq,
            "rf_seq": rf_seq,
            "lag_steps": int(lag),
            "step_wall_ms": step_wall * 1000.0,
            "sim_dt_s": float(step_size),
            "rtf": float(rtf),
        })
        self._step_idx +=1
        ## Logging end

    def run(self, num_robot, num_tx_infra):
        '''
        Input for _all shape:
        aabs: [numrobot, rx, i, tx, path]
        mask: [numrobot, rx, i, tx, path]
        vertices: [numrobot, rx, i, tx, path, depth, 3]
        objects: [numrobot, rx, i, tx, path, depth]
        tx_loc: [numinfra, 3]
        rx_loc: [numrobot, 3]
        '''

        aabs_all = self._last_aabs
        mask_all = self._last_mask
        vertices_all = self._last_vertices
        objects_all = self._last_objects

        robot_pose_all = self._robot_pose
        tx_loc_all = self.tx_pose

        self.draw.clear_lines()
        for i in range(num_tx_infra):
            for r in range(num_robot):
                aabs_ = aabs_all[r, 0, i, 0, :]
                mask_ = mask_all[r, 0, i, 0, :]
                vertices_ = vertices_all[r, 0, i, 0, :, :, :]
                objects_ = objects_all[r, 0, i, 0, :, :]
                robot_pose = robot_pose_all[r]
                tx_loc = tx_loc_all[i]

                objects, vertices, aabs = objects_[mask_], vertices_[mask_], aabs_[mask_]

                start_list, stop_list, colors, thickness = self.convert_data_into_line(objects, vertices, aabs, robot_pose, tx_loc, b=True)

                for ray_start, ray_stop, color, size in zip(start_list, stop_list, colors, thickness):
                        self.draw.draw_lines(ray_start, ray_stop, color, size)


    def convert_data_into_line(self, objects, vertices, aabs, robot_pose, tx_loc, r=False, g=False, b=False):
        '''
        Only first antenna in every array will be displayed in this version
        all parameters must be masked,
        shape:
        objects [Npath, depth]
        vertices [Npath, depth, 3]
        aabs [Npath]
        robot_pose [3]
        tx_loc [3]
        '''

        robot_x = robot_pose[0]
        robot_y = robot_pose[1]
        robot_z = robot_pose[2]

        cmyk, thick = self.generate_path_properties(aabs, r, g, b)

        # Predefine common points
        tx_loc_tuple = tuple(tx_loc)
        rx_loc_tuple = tuple((robot_x, robot_y, robot_z))

        # Initialize the lists to avoid dynamic resizing in the loop
        lines_start, lines_stop, colors, thickness = [], [], [], []

        for i in range(len(vertices)):
            valid_indices = np.where(objects[i] == 258)[0]

            # If no valid points, add a single line from tx to rx
            if valid_indices.size == 0:
                lines_start.append([tx_loc_tuple])
                lines_stop.append([rx_loc_tuple])
                colors.append([cmyk[i]])
                thickness.append([thick[i]])
                continue

            # Handle valid points
            valid_vertices = vertices[i, valid_indices]
            line_start, line_stop = [tx_loc_tuple], [tuple(valid_vertices[0])]

            # Directly create the start-stop sequences in a vectorized way
            diff = np.diff(valid_indices) == 1  # True where consecutive indices
            for j, consecutive in enumerate(diff):
                line_start.append(tuple(valid_vertices[j]))
                if consecutive:
                    line_stop.append(tuple(valid_vertices[j + 1]))
                else:
                    # Non-consecutive: Connect last valid point to the final valid point
                    line_stop.append(tuple(valid_vertices[-1]))
                    break

            # Connect the last valid point to the rx location
            line_start.append(tuple(valid_vertices[-1]))
            line_stop.append(rx_loc_tuple)

            # Append data for the current line
            lines_start.append(line_start)
            lines_stop.append(line_stop)
            colors.append([cmyk[i]] * len(line_stop))
            thickness.append([thick[i]] * len(line_stop))

        # Handle the empty case if no lines were created
        if not lines_start:
            lines_start = [[[(0., 0., 0.)]]]
            lines_stop = [[[(0., 0., 0.)]]]
            colors = [[[(0, 0, 0, 0)]]]
            thickness = [[[0]]]

        return lines_start, lines_stop, colors, thickness

    def generate_path_properties(self, aabs, r=False, g=False, b=True):
        a_flat = aabs.flatten()
        min_a, max_a = np.min(a_flat), np.max(a_flat)
        a_norm = (a_flat - min_a) / (max_a - min_a)

        if r:
            r = np.ones_like(a_norm)
        else:
            r = np.zeros_like(a_norm)

        if g:
            g = np.ones_like(a_norm)
        else:
            g = np.zeros_like(a_norm)

        if b:
            b = np.ones_like(a_norm)
        else:
            b = np.zeros_like(a_norm)

        alpha = a_norm * 2
        alpha = np.clip(alpha, 0.1, 1)
        thick = np.full_like(a_norm, 2.0)

        colors = np.column_stack((r, g, b, alpha))
        return colors, thick

    def on_shutdown(self):
        for key in [
            "pose_seq_shm", "pose_shape_shm", "rx_shm",
            "tx_seq_shm", "tx_shape_shm", "tx_shm",
            "rf_seq_shm", "rf_shape_shm",
            "aabs_shm", "mask_shm", "vert_shm", "obj_shm"
        ]:
            try:
                self.shm[key].close()
            except Exception:
                pass
            try:
                self.shm[key].unlink()
            except Exception:
                pass
        try:
            self._isaac_log.close()
        except Exception:
            pass


### Logging
import os, json, time, csv
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional

def now_ns() -> int:
    return time.time_ns()

def wall_s() -> float:
    return time.perf_counter()

def mkdirp(p: str):
    os.makedirs(p, exist_ok=True)

@dataclass
class RunConfig:
    run_id: str
    scene: str
    frequency_hz: float
    robots_R: int
    infra_I: int
    rx_rows: int
    rx_cols: int
    tx_rows: int
    tx_cols: int
    Nr: int
    Nt: int
    max_depth: int
    max_num_paths_per_src: int
    los: bool
    specular_reflection: bool
    diffuse_reflection: bool
    sim_dt: float  # Isaac physics dt if known; else set -1
    cadence_k: int

class CSVLogger:
    """
    Buffered CSV logger: keep files open and flush every N rows.
    """
    def __init__(self, path: str, fieldnames, flush_every: int = 50):
        mkdirp(os.path.dirname(path))
        self.f = open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fieldnames)
        self.w.writeheader()
        self.flush_every = flush_every
        self.n = 0

    def log(self, row: Dict[str, Any]):
        self.w.writerow(row)
        self.n += 1
        if self.n % self.flush_every == 0:
            self.f.flush()

    def close(self):
        try:
            self.f.flush()
            self.f.close()
        except Exception:
            pass

def save_config(out_dir: str, fname: str, cfg: RunConfig):
    mkdirp(out_dir)
    with open(os.path.join(out_dir, fname), "w") as f:
        json.dump(asdict(cfg), f, indent=2)




