import math
import yaml
import numpy as np
import geopandas as gpd
import re
from pathlib import Path
from shapely.geometry import Point
from collections import defaultdict
from pyproj import Transformer


# Constants
TURN_STRAIGHT = 0
TURN_LEFT = 1
TURN_RIGHT = 2
LANE_TYPE_ROAD = 1

# =======================
# Load map and parameters
#========================
def load_config(cfg_path: str) -> dict:
    cfg_path = Path(cfg_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    return cfg

class PipelineConfig:
    def __init__(self, cfg: dict):
        self.map_gpkg = cfg["map"]["gpkg"]
        self.area = cfg["map_area"]
        self.search = cfg["search"]
        self.geometry = cfg["geometry"]
        self.approach = cfg["approach"]
        self.collision = cfg["collision"]
        self.behavior = cfg["behavior"]
        self.logging = cfg["logging"]

    # ---- Common shortcuts ----
    @property
    def radius_outer(self):
        return self.search["radius_outer"]

    @property
    def radius_inner(self):
        return self.search["radius_inner"]

    @property
    def min_relation_count(self):
        return self.search["min_relation_count"]

    @property
    def eps_touch(self):
        return self.geometry["eps_touch"]

    @property
    def eps_heading(self):
        return self.geometry["eps_heading"]

    @property
    def horizon_length(self):
        return self.approach["horizon_length"]

    @property
    def collision_buffer(self):
        return self.collision["buffer_width"]

    @property
    def default_wait_time(self):
        return self.behavior["default_wait_time"]

_pair_id = 0

# =================
# Helpers
# =================
def validate_center_pt(lat, lon, cfg: PipelineConfig):
    """
    Validate user input center point.

    Checks:
    1. Type & value validity
    2. Scope constraint (Tartu city bbox)
    """

    # ---------- 1. format check ----------
    try:
        lat = float(lat)
        lon = float(lon)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid center_pt format: lat={lat}, lon={lon}")

    # ---------- 2. scope check ----------

    bbox = cfg.area
    if not (
        bbox["y_min"] <= lat <= bbox["y_max"] and
        bbox["x_min"] <= lon <= bbox["x_max"]
    ):
        raise ValueError(
            f"Center point ({lat}, {lon}) outside configured map area: "
            f"lon[{bbox['x_min']}, {bbox['x_max']}], "
            f"lat[{bbox['y_min']}, {bbox['y_max']}]"
        )

    return lat, lon


def project_point_to_crs(pt_wgs: Point):
    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:3301",
        always_xy=True
    )
    x, y = transformer.transform(pt_wgs.x, pt_wgs.y)
    return Point(x, y)

def log_invalid(msg, obj=None):
    if obj is not None:
        print(f"[INVALID] {msg}: {obj}")
    else:
        print(f"[INVALID] {msg}")


def aggregate_turn(turn_list):
    """
    turn encoding:
    0: straight
    1: left
    2: right
    """
    uniq = set(turn_list)

    # All same: 0+0, 1+1, 2+2
    if len(uniq) == 1:
        return next(iter(uniq))

    # 0 + 1
    if uniq == {0, 1}:
        return 1

    # 0 + 2
    if uniq == {0, 2}:
        return 2

    # Anything else: conflict (map error)
    raise ValueError(f"Conflicting turn directions: {turn_list}")

# >>> ADDED: safe wrapper
def aggregate_turn_from_lanes(lane_ids, lanes_gdf):
    """
    lane_ids: List[int]  # internal lane sequence
    """
    turns = []

    for lid in lane_ids:
        if lid not in lanes_gdf.index:
            continue
        t = lanes_gdf.loc[lid].turn_direction
        if t is not None:
            turns.append(int(t))

    if not turns:
        return None

    return aggregate_turn(turns)

def heading_of_lane(lane_geom):
    p0, p1 = lane_geom.coords[0], lane_geom.coords[-1]
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    return math.atan2(dy, dx)

def classify_relative(h_ego, h_npc):
    """
    Relative position of NPC w.r.t ego approach direction.

    Angle convention:
    diff = angle from ego to npc, CCW positive, range (-pi, pi]
    """

    diff = (h_npc - h_ego + math.pi) % (2 * math.pi) - math.pi
    deg = math.degrees(diff)

    # opposite: |deg| >= 135
    if abs(deg) >= 135:
        return "OPPOSITE"

    # from_left: 45 ~ 135
    if 45 <= deg < 135:
        return "FROM_RIGHT"

    # from_right: -135 ~ -45
    if -135 < deg <= -45:
        return "FROM_LEFT"

    # Anything else: forward-ish (normally shouldn't happen in intersection logic)
    return "UNKNOWN"


def check_internal_collision(lanes_a, lanes_b, lanes_gdf):
    for ida in lanes_a:
        for idb in lanes_b:
            ga = lanes_gdf.loc[ida].geometry
            gb = lanes_gdf.loc[idb].geometry
            if ga.intersects(gb):
                return True
    return False

# ======================================
# This is for approaching lane traverse
# ======================================

def heading_diff(h1, h2):
    d = abs(h1 - h2)
    return min(d, 2 * math.pi - d)

def find_upstream_lanes(current_lane, lanes_gdf, eps=0.5):
    start_pt = Point(current_lane.geometry.coords[0])

    candidates = []
    for _, lane in lanes_gdf.iterrows():
        if lane.equals(current_lane):
            continue

        if int(lane.type) != LANE_TYPE_ROAD:
            continue

        end_pt = Point(lane.geometry.coords[-1])

        if end_pt.distance(start_pt) < eps:
            candidates.append(lane)

    return candidates

def select_best_upstream(current_lane, candidates):
    if not candidates:
        return None

    if len(candidates) == 1:
        return candidates[0]

    # Priority 1: straight lanes
    straight = [l for l in candidates if l.turn_direction == TURN_STRAIGHT]
    if straight:
        candidates = straight

    # Priority 2: minimal heading difference
    cur_h = heading_of_lane(current_lane.geometry)
    return min(
        candidates,
        key=lambda l: heading_diff(heading_of_lane(l.geometry), cur_h)
    )

def extract_approach_chain_by_laneid(
    start_lane_id,
    lanes_gdf,
    target_length,
    eps
):
    """
    Greedy upstream traversal until horizon length is reached.
    """
    if start_lane_id not in lanes_gdf.index:
        return [], []

    start_lane = lanes_gdf.loc[start_lane_id]

    if start_lane is None:
        raise ValueError("start_lane is None")

    chain = [start_lane]
    total_len = start_lane.geometry.length
    current = start_lane

    while total_len < target_length:
        candidates = find_upstream_lanes(
            current, lanes_gdf, eps=0.5
        )

        if not candidates:
            print(
                f"[WARN] No upstream lanes found for lane_id: {start_lane.name}. "
                f"Collected {total_len:.1f} m < {target_length} m"
            )
            break

        next_lane = select_best_upstream(current, candidates)
        if next_lane is None:
            break

        chain.append(next_lane)
        total_len += next_lane.geometry.length
        current = next_lane

    # ordered upstream → downstream
    return list(reversed(chain)), total_len

# ========================================
# This is for NPC Behavior Classification
# ========================================
def detect_stop_line(
    approach_lane_id,
    internal_lane_id,
    stoplines_gdf,
    lanes_gdf,
    eps
):
    """
    Returns:
        has_stop: bool
        stop_type: str | None
    """
    if approach_lane_id not in lanes_gdf.index:
        return [], []

    approach_lane = lanes_gdf.loc[approach_lane_id]

    if internal_lane_id not in lanes_gdf.index:
        return [], []

    intersection_lane = lanes_gdf.loc[internal_lane_id]

    # Combine geometry
    actor_path = approach_lane.geometry.union(
        intersection_lane.geometry
    ).buffer(eps)

    hits = stoplines_gdf[stoplines_gdf.intersects(actor_path)]

    if hits.empty:
        return False, None

    # Extract yield_type
    if 'subtype' in hits.columns:
        if (hits['subtype'] == 5).any():
            return True, 'stop'
        if hits['subtype'].between(2, 4).any():
            return True, 'yield'

    # Fallback
    return True, None

def classify_npc_behavior(
    ego_approach_lane,
    ego_internal_lane,
    npc_approach_lane,
    npc_internal_lane,
    stoplines_gdf,
    lanes_gdf,
    relative_pos: str,
    npc_turn: str,
    ego_turn: str,
    cfg
):
    """
    Returns NPC behavior attributes for scenario instantiation.
    """
    eps = cfg.eps_touch

    # ---- Step 1: stop line availability ----
    npc_has_stop, npc_stop_type = detect_stop_line(
        npc_approach_lane,
        npc_internal_lane,
        stoplines_gdf,
        lanes_gdf,
        eps
    )

    ego_has_stop, _ = detect_stop_line(
        ego_approach_lane,
        ego_internal_lane,
        stoplines_gdf,
        lanes_gdf,
        eps
    )

    if not npc_has_stop and ego_has_stop:
        yield_stop = False

    elif npc_has_stop and not ego_has_stop:
        yield_stop = True

    else:
        # ---- Step 2: relative position ----
        if relative_pos == "FROM_RIGHT":
            yield_stop = False

        elif relative_pos == "FROM_LEFT":
            yield_stop = True

        elif relative_pos == "OPPOSITE":
            # ---- Step 3: turn direction ----
            if npc_turn == "LEFT" and ego_turn != "LEFT":
                yield_stop = True
            else:
                yield_stop = False
        else:
            raise ValueError(f"Unknown relative_pos: {relative_pos}")

    # ---- Step 4: yield type ----
    if yield_stop:
        yield_type = npc_stop_type if npc_stop_type else "yield"
        wait_time = 5.0
    else:
        yield_type = None
        wait_time = 0.0

    return {
        "yield_stop": yield_stop,
        "yield_type": yield_type,
        "wait_time": wait_time
    }

# ==================
# Functions
# ==================

def infer_relation_lanes(r, lanes, tol=1e-6):
    """
    upstream: lane[-1] touches relation
    downstream: lane[0] touches relation
    """
    rel_geom = r.geometry

    upstream_ids = []
    downstream_ids = []

    for lid, lane in lanes.iterrows():
        geom = lane.geometry
        if geom is None or geom.is_empty:
            continue

        coords = list(geom.coords)
        if len(coords) < 2:
            continue

        start_pt = Point(coords[0])
        end_pt   = Point(coords[-1])

        if start_pt.distance(rel_geom) < tol:
            downstream_ids.append(lid)

        if end_pt.distance(rel_geom) < tol:
            upstream_ids.append(lid)

    if not upstream_ids or not downstream_ids:
        return None, None

    return upstream_ids, downstream_ids


def collect_candidate_relations(relations, lanes, center_gs, radius, min_cnt):
    roi = center_gs.buffer(radius).iloc[0]

    mask = relations.geometry.intersects(roi)
    rels = relations.loc[mask].copy()
    print("Selected relations:", len(rels))

    if len(rels) < min_cnt:
        raise RuntimeError("Too few relations in search radius")

    records = []

    for _, r in rels.iterrows():
        upstream_ids, downstream_ids = infer_relation_lanes(r, lanes)

        if upstream_ids is None or downstream_ids is None:
            print(f'{r.rid} has not upstream or downstream lanes')
            continue

        if isinstance(upstream_ids, (int, np.integer)):
            upstream_ids = [int(upstream_ids)]
        if isinstance(downstream_ids, (int, np.integer)):
            downstream_ids = [int(downstream_ids)]

        for uid in upstream_ids:
            if uid not in lanes.index:
                continue
            u = lanes.loc[uid]
            if int(u.type) != LANE_TYPE_ROAD:
                continue

            for did in downstream_ids:
                if did not in lanes.index:
                    continue
                d = lanes.loc[did]
                if int(d.type) != LANE_TYPE_ROAD:
                    continue

                if uid == did:
                    log_invalid(r, "same upstream/downstream")
                    continue

                records.append({
                    "rid": r.rid,
                    "geometry": r.geometry,
                    "upstream_laneid": uid,
                    "downstream_laneid": did
                })

    if not records:
        raise RuntimeError("No valid lane-lane relations found")

    return gpd.GeoDataFrame(records, crs=relations.crs)

def split_internal_relations(relations, center_gs, inner_radius):
    inner_buf = center_gs.buffer(inner_radius).iloc[0]

    mask = relations.geometry.intersects(inner_buf)

    inner_gdf = relations[mask].copy()
    print(f'International Relations: {inner_gdf["rid"].unique().tolist()}')

    outer_gdf = relations[~mask].copy()
    print(f'Intersection Boundary Relations: {outer_gdf["rid"].unique().tolist()}')

    return inner_gdf, outer_gdf


def classify_entry_exit(relations_gdf):
    indeg, outdeg = defaultdict(int), defaultdict(int)

    for _, r in relations_gdf.iterrows():
        outdeg[int(r.upstream_laneid)] += 1
        indeg[int(r.downstream_laneid)] += 1

    entry_rows = []
    exit_rows = []

    for _, r in relations_gdf.iterrows():
        if outdeg[int(r.upstream_laneid)] > 1:
            entry_rows.append(r)
        elif indeg[int(r.downstream_laneid)] > 1:
            exit_rows.append(r)

    entry_gdf = gpd.GeoDataFrame(
        entry_rows,
        columns=relations_gdf.columns,
        crs=relations_gdf.crs
    )
    print(f'Entry Relations: {entry_gdf["rid"].unique().tolist()}')

    exit_gdf = gpd.GeoDataFrame(
        exit_rows,
        columns=relations_gdf.columns,
        crs=relations_gdf.crs
    )
    print(f'Exit Relations: {exit_gdf["rid"].unique().tolist()}')

    return entry_gdf, exit_gdf

def build_entry_exit_pairs(entry_rels, exit_rels, internal_rels, lanes):
    pairs = []
    global _pair_id

    for _, rin in entry_rels.iterrows():
        for _, rout in exit_rels.iterrows():
            if rin.downstream_laneid == rout.upstream_laneid:
                turn = aggregate_turn_from_lanes([rout.upstream_laneid], lanes)
                pairs.append({
                    'pair_id': _pair_id,
                    'entry': {
                        'rel_id': rin.rid,  # GeoDataFrame index
                        'upstream_laneid': rin.upstream_laneid,
                        'downstream_laneid': rin.downstream_laneid,
                        'geometry': rin.geometry
                    },
                    'exit': {
                        'rel_id': rout.rid,
                        'upstream_laneid': rout.upstream_laneid,
                        'downstream_laneid': rout.downstream_laneid,
                        'geometry': rout.geometry
                    },
                    'internal_lanes': [rout.upstream_laneid],
                    'turn_direction': turn
                })
                _pair_id += 1
                continue

            for _, rinter in internal_rels.iterrows():
                if (rinter.upstream_laneid == rin.downstream_laneid and
                    rinter.downstream_laneid == rout.upstream_laneid):
                    turn = aggregate_turn_from_lanes([rinter.upstream_laneid, rinter.downstream_laneid], lanes)
                    pairs.append({
                        'pair_id': _pair_id,
                        'entry': {
                            'rel_id': rin.rid,  # GeoDataFrame index
                            'upstream_laneid': rin.upstream_laneid,
                            'downstream_laneid': rin.downstream_laneid,
                            'geometry': rin.geometry
                        },
                        'exit': {
                            'rel_id': rout.rid,
                            'upstream_laneid': rout.upstream_laneid,
                            'downstream_laneid': rout.downstream_laneid,
                            'geometry': rout.geometry
                        },
                        'internal_lanes': [rinter.upstream_laneid, rinter.downstream_laneid],
                        'turn_direction': turn
                    })
                    _pair_id += 1

    return pairs

def compute_relative_positions(pairs):
    results = {}

    for ego in pairs:
        ego_rid = ego["entry"]["rel_id"]
        h_ego = heading_of_lane(ego["entry"]["geometry"])

        for npc in pairs:
            npc_rid = npc["entry"]["rel_id"]

            if ego_rid == npc_rid:
                continue

            h_npc = heading_of_lane(npc["entry"]["geometry"])
            results[(ego_rid, npc_rid)] = classify_relative(h_ego, h_npc)

    return results

# >>> ADDED: user selects only one ego entry lane from all detected entry lanes
def select_ego_entry_lane(pairs):
    entry_lane_ids = sorted({
        int(p["entry"]["upstream_laneid"])
        for p in pairs
    })

    if not entry_lane_ids:
        raise RuntimeError("No entry lane IDs found from entry-exit pairs.")

    print("\nAvailable ego entry lane IDs:")
    for i, lane_id in enumerate(entry_lane_ids, start=1):
        print(f"  [{i}] lane_id = {lane_id}")

    while True:
        s = input("\nPlease select ego entry lane ID: ").strip()

        try:
            selected = int(s)
        except ValueError:
            print("Invalid input. Please enter a valid lane ID.")
            continue

        if selected not in entry_lane_ids:
            print(f"Lane ID {selected} is not in available entry lanes.")
            continue

        print(f"[INFO] Selected ego entry lane: {selected}")
        return selected

def build_collision_matrix(
    pairs,
    rel_pos,
    lanes,
    stoplines,
    cfg,
    # >>> ADDED: restrict scenarios to selected ego entry lane
    ego_entry_lane_filter=None
):
    scenarios = []
    sid = 0

    # =========================
    # Approach cache
    # =========================
    approach_cache = {}

    def get_approach(lane_id):
        """
        Cached wrapper for extract_approach_chain_by_laneid
        """
        if lane_id not in approach_cache:
            chain, total_len = extract_approach_chain_by_laneid(
                lane_id,
                lanes,
                cfg.horizon_length,
                cfg.eps_touch
            )
            approach_cache[lane_id] = chain
        return approach_cache[lane_id]

    for ego in pairs:
        ego_rid = ego["entry"]["rel_id"]

        # ---------- Ego approach / exit ----------
        ego_entry_lane = ego["entry"]["upstream_laneid"]

        # >>> ADDED: only keep scenarios with selected ego entry lane
        if ego_entry_lane_filter is not None:
            if int(ego_entry_lane) != int(ego_entry_lane_filter):
                continue

        ego_approach = get_approach(ego_entry_lane)
        ego_exit_lane = ego["exit"]["downstream_laneid"]

        for npc in pairs:
            npc_rid = npc["entry"]["rel_id"]

            if ego_rid == npc_rid:
                continue

            # ---------- NPC approach / exit ----------
            npc_entry_lane = npc["entry"]["upstream_laneid"]
            npc_approach = get_approach(npc_entry_lane)
            npc_exit_lane = npc["exit"]["downstream_laneid"]

            # ---------- Conflict ----------
            conflict = check_internal_collision(
                ego["internal_lanes"],
                npc["internal_lanes"],
                lanes
            )

            # >>> ADDED: only output conflict scenarios
            if not conflict:
                continue

            # ---------- NPC behavior ----------
            npc_behavior = classify_npc_behavior(
                ego_approach_lane=ego["entry"]["upstream_laneid"],
                ego_internal_lane=ego["entry"]["downstream_laneid"],
                npc_approach_lane=npc["entry"]["upstream_laneid"],
                npc_internal_lane=npc["entry"]["downstream_laneid"],
                stoplines_gdf=stoplines,
                lanes_gdf=lanes,
                relative_pos=rel_pos[(ego_rid, npc_rid)],
                ego_turn=ego["turn_direction"],
                npc_turn=npc["turn_direction"],
                cfg=cfg
            )

            # ---------- Scenario ----------
            scenarios.append({
                "ego": {
                    **ego,
                    "approach_lanes": ego_approach,
                    "exit_lane": ego_exit_lane
                },

                "npc": {
                    **npc,
                    "approach_lanes": npc_approach,
                    "exit_lane": npc_exit_lane
                },

                "relative_pos": rel_pos[(ego_rid, npc_rid)],
                "conflict": conflict,
                "npc_behavior": npc_behavior
            })

            sid += 1

    print(f"[INFO] Approach cache size: {len(approach_cache)} lanes cached")
    print(f"[INFO] Conflict scenarios generated: {len(scenarios)}")

    return scenarios

def normalize_scenario(raw_scn, scenario_id, map_gpkg):
    ego = raw_scn["ego"]
    npc = raw_scn["npc"]

    ego_approach = [int(l.name) for l in ego["approach_lanes"]]
    npc_approach = [int(l.name) for l in npc["approach_lanes"]]

    return {
        "scenario_id": scenario_id,

        "map": {
            "gpkg": str(map_gpkg)
        },

        "actors":{
            "ego": {
                "approach_lanes": ego_approach,
                "internal_lanes": ego["internal_lanes"],
                "exit_lanes": [int(ego["exit_lane"])]
            },

            "npc": {
                "approach_lanes": npc_approach,
                "internal_lanes": npc["internal_lanes"],
                "exit_lanes": [int(npc["exit_lane"])]
            }
        },

        "conflict": {
            "relative_pos": raw_scn["relative_pos"],
            "collision": raw_scn["conflict"]
        },

        "behavior": {
            "yield_stop": raw_scn["npc_behavior"]["yield_stop"],
            "yield_type": raw_scn["npc_behavior"]["yield_type"]
        },

        # ADDED - defult
        "model": {
            "collision_model": True
        }
    }

# >>> MODIFIED: now scenario_id depends on output folder name + numeric index
def normalize_scenarios(raw_scenarios, output_folder, map_gpkg):
    output_dir = Path(output_folder)
    prefix = sanitize_folder_name(output_dir.name)

    normalized = []
    for idx, raw_scn in enumerate(raw_scenarios, start=1):
        scenario_id = f"{prefix}_{idx:03d}_test"
        normalized.append(
            normalize_scenario(
                raw_scn=raw_scn,
                scenario_id=scenario_id,
                map_gpkg=map_gpkg
            )
        )

    return normalized


# >>> ADDED: safe file/folder prefix
def sanitize_folder_name(name):
    name = name.strip()
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", name)
    return name

# >>> ADDED: custom YAML dumper to match expected output style
class ScenarioYamlDumper(yaml.SafeDumper):
    pass


# >>> ADDED: dump lists as inline style, e.g. [2409, 2681, 2687]
def represent_list_inline(dumper, data):
    return dumper.represent_sequence(
        "tag:yaml.org,2002:seq",
        data,
        flow_style=True
    )
ScenarioYamlDumper.add_representer(list, represent_list_inline)

# >>> ADDED: real YAML file generation
def write_scenarios_to_yaml(scenarios, output_folder):
    output_dir = Path(output_folder)
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = sanitize_folder_name(output_dir.name)

    yaml_paths = []

    for idx, scn in enumerate(scenarios, start=1):
        file_name = f"{prefix}_{idx:03d}_test.yaml"
        out_path = output_dir / file_name

        with open(out_path, "w", encoding="utf-8") as f:
            yaml.dump(
                scn,
                f,
                Dumper=ScenarioYamlDumper,
                sort_keys=False,
                allow_unicode=True
            )

        yaml_paths.append(out_path)

    print(f"[INFO] {len(yaml_paths)} YAML files written to: {output_dir}")
    return yaml_paths

# ================================
# Obtain user input
# ================================
def parse_latlon(s: str):
    """
    Parse input like:
    '58.3598557°, 26.7163025°'
    '58.3598557,26.7163025'
    """
    try:
        s = s.replace("°", "").strip()
        parts = [p.strip() for p in s.split(",")]

        if len(parts) != 2:
            raise ValueError("Expect format: lat, lon")

        lat = float(parts[0])
        lon = float(parts[1])

        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("Latitude or longitude out of range")

        return lat, lon

    except Exception as e:
        raise ValueError(
            "Invalid coordinate format.\n"
            "Example: 58.3598557°, 26.7163025°"
        ) from e

def parse_optional_radius(prompt):
    s = input(f"{prompt} (press Enter to use config default): ").strip()
    if s == "":
        return None
    try:
        r = float(s)
        if r <= 0:
            raise ValueError
        return r
    except ValueError:
        print("Invalid radius, using config default.")
        return None

def get_user_input():
    while True:
        try:
            coord_input = input(
                "Please enter intersection center point in (lat, lon)，for example:\n"
                "  58.3598557°, 26.7163025°\n> "
            )
            lat, lon = parse_latlon(coord_input)
            break
        except ValueError as e:
            print(f"{e}\n Wrong format, please input valid coordinates.\n")

    radius_inner = parse_optional_radius("Please enter inner radius")
    radius_outer = parse_optional_radius("Please enter outer radius")

    return lat, lon, radius_outer, radius_inner

# =======================
# Pipeline
# =======================
class CollisionMatrixPipeline:
    def __init__(self, lanes_gdf, relations_gdf, stoplines_gdf, cfg):
        self.lanes = lanes_gdf
        self.relations = relations_gdf
        self.stoplines = stoplines_gdf
        self.cfg = cfg

    def run(self, lat, lon, radius_outer, radius_inner):
        # ---- input validation ----
        lat, lon = validate_center_pt(lat, lon, self.cfg)

        # ---- default parameters ----
        radius_outer = self.cfg.radius_outer if radius_outer is None else radius_outer
        radius_inner = self.cfg.radius_inner if radius_inner is None else radius_inner
        print(f"Using radius: inner={radius_inner}, outer={radius_outer}")

        min_relation_count = self.cfg.min_relation_count

        # >>> MODIFIED: correct projection
        center_wgs = Point(lon, lat)
        center_utm = project_point_to_crs(center_wgs)
        center_gs = gpd.GeoSeries([center_utm], crs=3301)

        # Step 2 - Candidate Relation Collection
        relations = collect_candidate_relations(
            self.relations,
            self.lanes,
            center_gs,
            radius_outer,
            min_relation_count
        )

        # Step 3 - Identify internal relations
        internal_rels, external_rels = split_internal_relations(
            relations,
            center_gs,
            radius_inner
        )

        print(f"total {len(external_rels)} relation records found for intersection boundaries")

        if len(external_rels) < min_relation_count:
            raise RuntimeError(
                f"Insufficient relations: "
                f"{len(external_rels)} < {min_relation_count}"
            )

        # Step 4 - Entry / Exit
        entry_rels, exit_rels = classify_entry_exit(external_rels)
        print(f"total {len(entry_rels)} relation records found for intersection entry")

        # Step 5 - Entry-Exit Pairing
        pairs = build_entry_exit_pairs(
            entry_rels,
            exit_rels,
            internal_rels,
            self.lanes
        )
        print(f"total {len(pairs)} pairs found for intersection scenarios")

        # >>> ADDED: select one ego entry lane instead of full-covering all entries
        ego_entry_lane = select_ego_entry_lane(pairs)

        # Step 6 - Relative Positions
        rel_pos = compute_relative_positions(pairs)
        print(f'relative position: {rel_pos}')

        # Step 7 - Scenario Instances
        scenarios = build_collision_matrix(
            pairs,
            rel_pos,
            self.lanes,
            self.stoplines,
            self.cfg,
            # >>> ADDED
            ego_entry_lane_filter=ego_entry_lane
        )

        return scenarios

# =========================
# Main
# =========================

if __name__ == "__main__":
    cfg_dict = load_config("config.yaml")
    cfg = PipelineConfig(cfg_dict)

    lanes_gdf = gpd.read_file(cfg.map_gpkg, layer="lanes")
    lanes_gdf = lanes_gdf.to_crs(epsg=3301)
    lanes_gdf = lanes_gdf.set_index("lane_id") #modified
    relations_gdf = gpd.read_file(cfg.map_gpkg, layer="relations")
    relations_gdf = relations_gdf.to_crs(epsg=3301)
    stoplines_gdf = gpd.read_file(cfg.map_gpkg, layer="stop_lines")
    stoplines_gdf = stoplines_gdf.to_crs(epsg=3301)

    pipeline = CollisionMatrixPipeline(lanes_gdf, relations_gdf, stoplines_gdf, cfg)

    # User interaction
    lat, lon, outer_r, inner_r = get_user_input()

    # >>> ADDED: user-defined output folder
    output_folder = input(
        "\nPlease enter output folder for YAML files:\n> "
    ).strip()

    if output_folder == "":
        raise ValueError("Output folder cannot be empty.")

    # Run
    raw_scenarios = pipeline.run(
        lat=lat,
        lon=lon,
        radius_outer=outer_r,
        radius_inner=inner_r
    )

    scenarios = normalize_scenarios(
        raw_scenarios=raw_scenarios,
        output_folder=output_folder,
        map_gpkg=cfg.map_gpkg
    )

    print(f"Total {len(scenarios)} scenario instances generated")

    # >>> ADDED: real YAML file writing
    write_scenarios_to_yaml(
        scenarios=scenarios,
        output_folder=output_folder
    )