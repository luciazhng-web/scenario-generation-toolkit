import yaml
import numpy as np
import geopandas as gpd
from scipy.signal import square
from shapely.ops import substring, transform
from shapely.geometry import mapping, LineString, Point
from pathlib import Path
from pyproj import Transformer

# version with V003:
# 1. conflict zone added
# 2. frist possible conflict point for ttc
# 3. scenario mode updates:
#    3.1 collision mode - collision-based (worst-case) -- unchanged
#    3.2 yielding mode - yield_stop: True -- stop at stop line(point) forever(not in geojson but in bag file)
#    3.3 yielding mode - yield_stop: False -- fall back to collision-based

# version with V004:
# 1. conflict point removed
# 2. export stop point for ego (extract crossing length)
# 3. conflict zone for collision mode only
# 4. fix issue with turn_speed when ego stop line type is 5
# 5. adjust the duration calculations
# 6. delay parameter with lower/upper bound

# =========================
# Constants
# =========================

DEFAULT_SPEED = 30.0           # km/h
DEFAULT_DECELERATION = 1.0     # m/s^2
DEFAULT_LENGTH = 5.0
DEFAULT_WIDTH = 2.0
DEFAULT_APPROACH_DIST = 100
DEFAULT_EXIT_DIST = 30
DEFAULT_WAIT_TIME_A = 5.0     # for yielding model A
DEFAULT_WAIT_TIME_B = 0.01    # for yielding model B
EGO_TO_FRONT = 4.0
DEFAULT_BUF_STOPLINE = 1.0     # NPC stops 1.0 m ahead of stop line

EGO_DELAY = 0.0
NPC_DELAY = 0.0

YIELD_SPEED = 25.0              # from planning.yaml of autoware_mini
LATERAL_ACC_LIM = 1.5           # from planning.yaml of autoware_mini
REACT_TIME = 1.6
BUFFER = 0.35                   # to align with safety_box_width = 2.7
DECISION_HORIZON = 5.0

# =========================
# Helper
# =========================
def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def kmh_to_ms(v):
    return v / 3.6

def concat_linestrings_ordered(*geoms, tol=1e-6):
    coords = list(geoms[0].coords)
    prev = geoms[0]

    for geom in geoms[1:]:
        pts = list(geom.coords)
        if prev.project(Point(pts[-1])) < prev.project(Point(pts[0])):
            pts.reverse()
        if Point(coords[-1]).distance(Point(pts[0])) < tol:
            pts = pts[1:]
        coords.extend(pts)
        prev = LineString(coords)

    return LineString(coords)

def extract_lane_geometry(gdf, lane_ids):
    geoms = []
    for lid in lane_ids:
        row = gdf[gdf["lane_id"] == lid]
        if row.empty:
            raise ValueError(f"Lane {lid} not found")
        geoms.append(row.geometry.iloc[0])
    return concat_linestrings_ordered(*geoms)

def compute_actor_speed(lanes_gdf, lane_ids):
    subset = lanes_gdf[lanes_gdf["lane_id"].isin(lane_ids)]

    if "ref_velocity" in subset.columns:
        ref_vals = subset["ref_velocity"].dropna()
        if len(ref_vals) > 0:
            return float(ref_vals.min())

    if "limit_velocity" in subset.columns:
        limit_vals = subset["limit_velocity"].dropna()
        if len(limit_vals) > 0:
            return float(limit_vals.min())

    return DEFAULT_SPEED

def exit_dist(actor_id, cfg, yield_stop, def_model):
    if actor_id == "ego":
        return DEFAULT_EXIT_DIST

    npc_cfg = cfg.get("actors", {}).get(actor_id)
    ego_cfg = cfg.get("actors", {}).get("ego")

    ego_exit = ego_cfg["exit_lanes"]
    npc_exit = npc_cfg["exit_lanes"]
    # merge scenario
    if ego_exit == npc_exit:
        # NPC yields in yielding model
        if yield_stop and not def_model:
            dist = DEFAULT_EXIT_DIST - 10
            return dist
        # NPC has priority or collision model
        else:
            dist = DEFAULT_EXIT_DIST + 10
            return dist
    else:
        return DEFAULT_EXIT_DIST

def linestring_to_xy(line, step=1.0):
    # step = 1.0 is based on waypoint_interval: 1.0 in autoware_mini
    length = line.length
    n = max(2, int(length / step))
    pts = [line.interpolate(i * step) for i in range(n + 1)]
    x = np.array([p.x for p in pts])
    y = np.array([p.y for p in pts])
    return x, y

def calculate_radius(x, y, n, eps=1e-10):
    """
    Compute the circumradius of triangles formed by points separated by `n`
    steps along a 2D polyline.

    For each index `i`, a triangle is formed by the points
    `(x[i-n], y[i-n])`, `(x[i], y[i])`, and `(x[i+n], y[i+n])`.
    The radius of the circumscribed circle of this triangle is computed.
    The resulting radius array has the same length as the input, with
    edge values replicated.

    The circumradius is computed using the relation:

        R = (a * b * c) / (4 * A)

    where `a`, `b`, and `c` are the triangle side lengths and `A` is the
    triangle area. The area is evaluated via the 2D cross product for
    numerical stability.

    Parameters
    ----------
    x, y : array_like
        Coordinates of the polyline points. Must have the same length.
    n : int
        Step size used to select points before and after each center point.
        If the path is too short, `n` is reduced to `(len(x) - 1) // 2`.
    eps : float, optional
        Small positive value used to clamp the triangle area in order to
        avoid division by zero for collinear points.

    Returns
    -------
    radius : ndarray
        Array of circumcircle radii with the same length as `x` and `y`.
        The first and last `n` values are replicated from the nearest
        computed radius.

    Notes
    -----
    - Collinear or nearly collinear points yield very large radii.
    - If `n == 0` or fewer than three points are available, the function
      returns an array of `np.inf`.
    - This function is commonly used as a curvature-related measure for
      polylines.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    m = x.size

    # adjust n for very short paths
    n = min(n, (m - 1) // 2)

    # not enough points (or n becomes 0) -> radius undefined
    if n == 0 or m < 3:
        return np.full(m, np.inf, dtype=float)

    ax, ay = x[:-2*n], y[:-2*n]
    bx, by = x[n:-n],  y[n:-n]
    cx, cy = x[2*n:],  y[2*n:]

    # side lengths
    a = np.hypot(bx - ax, by - ay)
    b = np.hypot(cx - ax, cy - ay)
    c = np.hypot(cx - bx, cy - by)

    # twice triangle area via cross product: |(B-A) x (C-A)|
    area2 = np.abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
    area2 = np.maximum(area2, eps)  # avoid divide-by-zero / huge spikes

    # circumradius: R = abc / (4A) = abc / (2 * area2)
    radius_mid = (a * b * c) / (2 * area2)

    # extend back to original length
    return np.pad(radius_mid, (n, n), mode="edge")

# =========================
# Stop Point
# =========================
def compute_stop_point_utm(
    approach_geom_full_utm,
    approach_geom_utm,
    stoplines_gdf
):
    """
    Returns stop point in UTM.
    Priority:
      1) Stop line intersection with approach+intersection path
      2) End of approach lane (intersection boundary)
    """

    # Extract stop point geometry based on stop line + approach_geom_full_utm
    hits = stoplines_gdf[stoplines_gdf.intersects(approach_geom_full_utm)]
    if hits.empty:
        print("No stop line intersects approach path, fallback to lane end")
        # Fallback: approach boundary
        return Point(approach_geom_utm.coords[-1]), None

    stop_line_type = int(hits.iloc[0]['subtype'])
    stop_line = hits.geometry.iloc[0]
    inter = stop_line.intersection(approach_geom_full_utm)

    if inter.is_empty:
        print("No stop line found on the path")
        # Fallback: approach boundary
        return Point(approach_geom_utm.coords[-1]), None

    if inter.geom_type == "Point":
        return inter, stop_line_type
    elif inter.geom_type.startswith("Multi"):
        return list(inter.geoms)[0], stop_line_type
    else:
        return inter.centroid, stop_line_type

# ---------------------------------------
# Utility: Compute FPCP (NEW) - projected
# ---------------------------------------
def conflict_point(ls, conflict_poly):
    inter = ls.intersection(conflict_poly)

    if inter.is_empty:
        print(f'No conflict_poly')
        return None

    coords = list(conflict_poly.exterior.coords)
    distances = [ls.project(Point(p)) for p in coords]

    min_dist = min(distances)
    max_dist = max(distances)
    fpcp = ls.interpolate(min_dist)
    lpcp = ls.interpolate(max_dist)

    return fpcp, lpcp

# -------------------------------
# Utility: Build NPC trajectory (NEW)
# -------------------------------
def build_npc_trajectory(npc, start_dist_npc):
    pre_conflict_npc = substring(npc["pre_conflict_raw"], start_dist_npc, npc["pre_conflict_raw"].length)
    traj = concat_linestrings_ordered(pre_conflict_npc, npc["post_conflict"])
    return traj

# =========================
# Timing Models
# =========================

def compute_time_to_point(dist, speed_kmh):
    v = kmh_to_ms(speed_kmh)
    return dist / v if v > 0 else float("inf")

def compute_stop_distance(speed_kmh, decel):
    v = kmh_to_ms(speed_kmh)
    return v * v / (2 * decel)

# =========================
# Main
# =========================

def main():
    # load scenario instance yaml file
    cfg = load_yaml("D://ScenGen//pythonProject//SceneGen//Examples//eq_01.yaml")
    def_model = cfg.get("model", {}).get("collision_model", True)
    col_flag = cfg.get("conflict", {}).get("collision", False)
    yield_stop = cfg.get("behavior", {}).get("yield_stop", False)

    lanes_gdf = gpd.read_file(cfg["map"]["gpkg"], layer="lanes").to_crs(3301)
    stoplines_gdf = gpd.read_file(cfg["map"]["gpkg"], layer="stop_lines").to_crs(3301)

    to_wgs84 = Transformer.from_crs(3301, 4326, always_xy=True).transform

    # parameters
    approach_dist = DEFAULT_APPROACH_DIST
    lateral_acceleration_limit = LATERAL_ACC_LIM

    features = []
    fid = 0

    # =============================
    # Phase 1 — Geometric template
    # =============================

    actors = {}

    for actor_id, actor_cfg in cfg["actors"].items():

        approach_lanes = actor_cfg["approach_lanes"]
        internal_lanes = actor_cfg["internal_lanes"]
        exit_lanes = actor_cfg["exit_lanes"]
        stopline_lanes = [approach_lanes[-1], internal_lanes[0]]

        ref_speed_init = compute_actor_speed(lanes_gdf, approach_lanes)

        approach_geom = concat_linestrings_ordered(extract_lane_geometry(lanes_gdf, approach_lanes))
        stopline_lanes_geom = concat_linestrings_ordered(extract_lane_geometry(lanes_gdf, stopline_lanes))
        exit_geom = extract_lane_geometry(lanes_gdf, exit_lanes)

        pre_conflict_raw = concat_linestrings_ordered(
            extract_lane_geometry(lanes_gdf, approach_lanes),
            extract_lane_geometry(lanes_gdf, internal_lanes)
        )

        # extract stop point
        stop_pt_utm, stop_type = compute_stop_point_utm(
            stopline_lanes_geom,
            approach_geom,
            stoplines_gdf
        )

        # check exit_distance
        exit_distance = exit_dist(actor_id, cfg, yield_stop, def_model)
        print(f'exit_distance for {actor_id} is {exit_distance}')

        # trim exit trajectory by exit_distance
        post_conflict = substring(
            exit_geom,
            0,
            exit_distance
        )

        actors[actor_id] = {
            "speed_init": ref_speed_init,
            "stop_pt_utm": stop_pt_utm,
            "stop_pt_type": stop_type,
            "pre_conflict_raw": pre_conflict_raw,
            "post_conflict": post_conflict
        }

    # ===============================
    # Phase 2 — Build ego trajectory
    # ===============================
    # ego's trajectory is the same for either collision model or yielding model
    ego = actors["ego"]

    # extract stop point to trim the approach trajectory
    dist_stop_ego_raw = ego["pre_conflict_raw"].project(ego["stop_pt_utm"])
    dist_stop_ego = dist_stop_ego_raw - EGO_TO_FRONT
    start_dist_ego = max(0.0, dist_stop_ego - approach_dist)
    print(f'Ego start_dist: {start_dist_ego}')

    pre_conflict_ego = substring(
        ego["pre_conflict_raw"],
        start_dist_ego,
        ego["pre_conflict_raw"].length
    )

    ego_traj_utm = concat_linestrings_ordered(pre_conflict_ego,
                    ego["post_conflict"]
    )

    ego_traj = transform(to_wgs84, ego_traj_utm )
    ego_stop_pt = transform(to_wgs84, ego["stop_pt_utm"])

    # obtain ego's reference speed when approaching intersection
    dist_to_stop_ego = dist_stop_ego - start_dist_ego
    ttz_ego = compute_time_to_point(dist_to_stop_ego, ego["speed_init"])

    # obtain ego's possible speed at intersection based on turn radius
    ego_cfg = cfg.get("actors", {}).get("ego")
    approach_ego = ego_cfg["approach_lanes"]
    internal_ego = ego_cfg["internal_lanes"]
    crossing_ego = ego["pre_conflict_raw"].length - dist_stop_ego_raw
    turn_lanes = [approach_ego[-1], internal_ego[0]]
    speed_inter = kmh_to_ms(compute_actor_speed(lanes_gdf, turn_lanes)) # reference speed of internal lane
    turn_segment = concat_linestrings_ordered(extract_lane_geometry(lanes_gdf, turn_lanes))
    x, y = linestring_to_xy(turn_segment, step=1.0)
    radius = calculate_radius(x, y, n=8)
    speed_radius = np.sqrt(lateral_acceleration_limit * radius)

    ego_stop_type = ego["stop_pt_type"]
    v_ego_ms = kmh_to_ms(ego["speed_init"])
    # if ego has any stop line
    if ego_stop_type is not None:
        # if ego has physical stop line
        if ego_stop_type == 5:
            t_sys = v_ego_ms
            print(f'ego stop for stop line, estimated delay time {round(t_sys,2)}')
            speed_new = np.fmin(speed_inter, speed_radius)
            v_acel = np.sqrt(2*crossing_ego) # a=1 m/s^2
            print(f'ego accelerate to cross with average speed {v_acel}')
            v_new = np.fmin(speed_new, v_acel)
            speed_turn = np.min(v_new)

        else:
            speed_yield = kmh_to_ms(YIELD_SPEED)  # speed for yield line
            speed_min = np.fmin(speed_yield, speed_inter)
            speed_new = np.fmin(speed_min, speed_radius)  # min speed when turning

            if np.min(speed_new) > v_ego_ms:
                print(f'Estimated speed at turn {round(np.min(speed_new), 2)} is higher than initial speed {round(v_ego_ms, 2)}')

            v_new = np.fmin(v_ego_ms, speed_new) # in case speed_new is higher than initial speed
            speed_turn = np.min(v_new)  # a possible min speed at intersection
            t_sys = (v_ego_ms - speed_turn) / 2.5
            print(f'ego slows down to turn or yield to yield line, estimated delay time {round(t_sys,2)}')
    else:
        speed_new = np.fmin(speed_inter, speed_radius) # min speed when turning

        if np.min(speed_new) > v_ego_ms:
            print(f'Estimated speed at turn {round(np.min(speed_new), 2)} is higher than initial speed {round(v_ego_ms, 2)}')

        v_new = np.fmin(v_ego_ms, speed_new)  # in case speed_new is higher than initial speed
        speed_turn = np.min(v_new)  # a possible min speed at intersection
        t_sys = (v_ego_ms - speed_turn) / 2.5
        print(f"ego's minimum speed at intersection is {round(speed_turn,2)} m/s, estimated NPC delay time {round(t_sys,2)}")

    # estimate wait time based on estimated ego movement
    crossing_time = crossing_ego / speed_turn
    print(f'estimated ego crossing time {round(crossing_time, 2)} s')

    duration = ttz_ego * 2.5 + crossing_time * 2 + t_sys

    #ego trajectory and stop line/point
    fid += 1
    features.append({
        "type": "Feature",
        "properties": {
            "fid": fid,
            "label": "ego",
            "speed": ego["speed_init"],
            "delay": EGO_DELAY,
            "duration": duration,
            "length": DEFAULT_LENGTH,
            "width": DEFAULT_WIDTH
        },
        "geometry": mapping(ego_traj)
    })

    # record crossing length - crossing_ego in duration
    ## It's better to change it to 'length' instead of using 'duration' ## to do
    fid += 1
    features.append({
        "type": "Feature",
        "properties": {
            "fid": fid,
            "label": "stop",
            "actor": "ego",
            "duration": round(crossing_ego, 2)
        },
        "geometry": mapping(ego_stop_pt)
    })

    for npc_id, npc in actors.items():
        if npc_id == "ego":
            continue

        # =======================
        # Yielding-based
        # =======================
        if not def_model:
            print(f'Ego initial distance to stop line/point: {dist_to_stop_ego}')
            print(f'Ego time to stop line/point: {ttz_ego}')

            # Calculate npc approach_dist based on TTZ
            stop_pt_npc = transform(to_wgs84, npc["stop_pt_utm"])
            dist_stop_npc_raw = npc["pre_conflict_raw"].project(npc["stop_pt_utm"])
            dist_stop_npc = dist_stop_npc_raw - DEFAULT_LENGTH/2 - DEFAULT_BUF_STOPLINE
            decel_dist_npc = compute_stop_distance(npc["speed_init"], DEFAULT_DECELERATION)
            v_npc = kmh_to_ms(npc["speed_init"])
            t_decel = v_npc / DEFAULT_DECELERATION
            t_cruise = ttz_ego - t_decel

            dist_cruise = v_npc * max(0.0, t_cruise)
            print(f'NPC needs {decel_dist_npc} m for a full stop, which takes {t_decel} s.')
            print(f'NPC cruise distance: {dist_cruise}')

            start_dist_npc = (dist_stop_npc
                              - decel_dist_npc
                              - dist_cruise
                              )
            print(f'NPC start_dist: {start_dist_npc}')
            print(f'NPC initial distance to stop line/point: {dist_stop_npc - start_dist_npc}')

            # ====================================
            # Yielding Mode - yield_stop = True
            # ====================================
            if yield_stop:
                if crossing_time is not None:
                    wait_time = crossing_time * 1.5  # a safer crossing window
                else:
                    wait_time = DEFAULT_WAIT_TIME_A

                # Stop Point for NPC behavior control
                fid += 1
                features.append({
                    "type": "Feature",
                    "properties": {
                        "fid": fid,
                        "label": "stop",
                        "actor": npc_id,
                        "delay": wait_time
                    },
                    "geometry": mapping(stop_pt_npc)
                })

                # ===================================
                # NPC trajectory for Yielding Model
                # ===================================

                pre_conflict_npc = substring(
                    npc["pre_conflict_raw"],
                    start_dist_npc,
                    npc["pre_conflict_raw"].length
                )

                traj = concat_linestrings_ordered(
                    pre_conflict_npc,
                    npc["post_conflict"]
                )

                npc_traj = transform(to_wgs84, traj)

                delays = [float(round(NPC_DELAY, 3)), float(round(t_sys, 3))]

                fid += 1
                features.append({
                    "type": "Feature",
                    "properties": {
                        "fid": fid,
                        "label": npc_id,
                        "speed": npc["speed_init"],
                        "delay": delays,
                        "duration": duration,
                        "length": DEFAULT_LENGTH,
                        "width": DEFAULT_WIDTH
                    },
                    "geometry": mapping(npc_traj)
                })

        # ===============================================
        # Collision Model - not depend on yield_stop flag
        # ===============================================
        elif col_flag:
            # build conflict zone for evaluation metrics
            ego_poly = ego["pre_conflict_raw"].buffer(DEFAULT_WIDTH / 2 + BUFFER, cap_style=2)  # cap_style=2 -> flat
            npc_poly = npc["pre_conflict_raw"].buffer(DEFAULT_WIDTH / 2, cap_style=2)
            conflict_poly = ego_poly.intersection(npc_poly)
            conflict_zone = transform(to_wgs84, conflict_poly)

            fid += 1
            features.append({
                "type": "Feature",
                "properties": {
                    "fid": fid,
                    "label": "conflict_zone",
                    "actor": npc_id
                },
                "geometry": mapping(conflict_zone)
            })

            # extract collision point else fall back to yielding model
            ego_fpcp, ego_lpcp = conflict_point(ego["pre_conflict_raw"], conflict_poly)
            npc_fpcp, _ = conflict_point(npc["pre_conflict_raw"], conflict_poly)

            dist_to_col_ego_raw = pre_conflict_ego.project(ego_fpcp)
            dist_to_col_lp_ego = pre_conflict_ego.project(ego_lpcp)
            length_clear = dist_to_col_lp_ego - dist_to_col_ego_raw
            dist_to_col_ego = dist_to_col_ego_raw - EGO_TO_FRONT
            ttc_ego = compute_time_to_point(dist_to_col_ego, ego["speed_init"])
            print(f'Ego initial distance to collision point: {dist_to_col_ego}')
            print(f'Ego time to collision point: {ttc_ego}')

            t_clear = length_clear / speed_turn
            t_upper = t_clear + t_sys + REACT_TIME +  DECISION_HORIZON
            print(f'estimated ego leave conflict zone time {round(t_clear, 2)} s; estimated upper bound for delay is {round(t_upper,3)}')

            delays = [float(round(t_sys,3)), float(round(t_upper,3))]

            # Calculate npc approach_dist based on TTC
            dist_to_col_npc_raw = npc["pre_conflict_raw"].project(npc_fpcp)
            dist_to_col_npc = dist_to_col_npc_raw - DEFAULT_LENGTH/2
            start_dist_npc = (dist_to_col_npc
                                - kmh_to_ms(npc["speed_init"]) * ttc_ego
                                )
            start_dist_npc = max(0, start_dist_npc)
            print(f'NPC start_dist: {start_dist_npc}')
            print(f'NPC collision_dist: {dist_to_col_npc}')

            # ====================================
            # NPC Trajectories for Collision Model
            # ====================================
            pre_conflict_npc = substring(
                npc["pre_conflict_raw"],
                start_dist_npc,
                npc["pre_conflict_raw"].length
            )

            traj = concat_linestrings_ordered(
                pre_conflict_npc,
                npc["post_conflict"]
            )

            npc_traj = transform(to_wgs84, traj)

            fid += 1
            features.append({
                "type": "Feature",
                "properties": {
                    "fid": fid,
                    "label": npc_id,
                    "speed": npc["speed_init"],
                    "delay": delays,
                    "duration": duration,
                    "length": DEFAULT_LENGTH,
                    "width": DEFAULT_WIDTH
                },
                "geometry": mapping(npc_traj)
            })

        else:
            print("Unsupported scene!")

   # =========================
    # Write output
    # =========================
    out = Path(f"{cfg['scenario_id']}.geojson")
    gpd.GeoDataFrame.from_features(features, crs="EPSG:4326").to_file(out, driver="GeoJSON")
    print(f"Generated {out}")

if __name__ == "__main__":
    main()
