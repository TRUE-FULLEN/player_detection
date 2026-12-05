import argparse
import os
import time
from collections import deque

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

from sports.common.team_seg import TeamClassifierSeg
from sports.common.view import ViewTransformer
from sports.configs.soccer import SoccerPitchConfiguration

PARENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PARENT_DIR)

BOTSORT_CONFIG_PATH = os.path.join(PROJECT_ROOT, 'configs', 'futebol_botsort.yaml')

# Caminhos dos modelos na pasta training/data
PLAYER_MODEL_PATH = os.path.join(PROJECT_ROOT, 'training', 'data', 'player_y26m_8gb_best.pt')
PITCH_MODEL_PATH = os.path.join(PROJECT_ROOT, 'training', 'data', 'pitch_y26x_keypoint_best.pt')

GOALKEEPER_CLASS_ID = 1
PLAYER_CLASS_ID = 2
REFEREE_CLASS_ID = 3

CONFIG = SoccerPitchConfiguration()

# Team 0 (Red), Team 1 (Blue), GK (Orange), Ref (Yellow), Neutral (Purple)
COLORS = ['#FF1744', '#2196F3', '#FF6347', '#FFD700', '#8000FF']
ELLIPSE_ANNOTATOR = sv.EllipseAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    thickness=2,
)
ELLIPSE_LABEL_ANNOTATOR = sv.LabelAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    text_color=sv.Color.from_hex('#FFFFFF'),
    text_padding=5,
    text_thickness=1,
    text_position=sv.Position.BOTTOM_CENTER,
)

# Parâmetros do Optical Flow (Lucas-Kanade esparso)
LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)

# Limite físico realista para invalidar posições (salto de homografia/tracking)
MAX_REALISTIC_SPEED_KMH = 38.0


def load_model(path: str, task: str, device: str) -> YOLO:
    if path.endswith('.engine'):
        return YOLO(path, task=task)
    return YOLO(path).to(device=device)


def run_test(
    source_video_path: str,
    device: str = 'cuda',
    pitch_every_n: int = 10,
    player_imgsz: int = 1024,
    kp_conf_thresh: float = 0.25,
):
    video_info = sv.VideoInfo.from_video_path(source_video_path)
    fps_video = video_info.fps if video_info.fps and video_info.fps > 0 else 25.0

    player_model = load_model(PLAYER_MODEL_PATH, task='detect', device=device)
    pitch_model = load_model(PITCH_MODEL_PATH, task='pose', device=device)

    # Identificação de equipas (masks=None para modelo de deteção)
    team_classifier = TeamClassifierSeg()

    cap = cv2.VideoCapture(source_video_path)
    if not cap.isOpened():
        raise RuntimeError(f'Não foi possível abrir o vídeo: {source_video_path}')

    prev_gray = None
    active_pts = None
    active_indices = None
    last_transformer = None

    # Estado de posições, velocidades e estatísticas por tracker_id
    last_valid_pos = {}          # tid -> (frame_idx, np.array([x_m, y_m]))
    speed_history = {}           # tid -> deque de velocidades válidas (km/h)
    max_speed_by_player = {}     # tid -> velocidade máxima válida (km/h)
    player_role = {}             # tid -> 'T0', 'T1', 'GK', 'REF'
    invalidated_by_player = {}   # tid -> nº de posições invalidadas
    invalidated_total = 0        # contador global de posições invalidadas

    fps_buffer = deque(maxlen=30)
    frame_idx = 0

    window_name = 'Teste Optical Flow (Equipas + Velocidades)'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        h, w = frame.shape[:2]
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ---------------------------------------------------------
        # 1. PITCH KEYPOINTS: YOLO a cada N frames, Optical Flow no resto
        # ---------------------------------------------------------
        need_yolo_pitch = (
            frame_idx % pitch_every_n == 1
            or active_pts is None
            or len(active_pts) < 4
        )

        kp_source = 'YOLO'
        if need_yolo_pitch:
            pitch_res = pitch_model(frame, imgsz=640, verbose=False)[0]
            kps = sv.KeyPoints.from_ultralytics(pitch_res)

            if len(kps.xy) > 0 and len(kps.xy[0]) > 0:
                xy = kps.xy[0]
                kp_conf = getattr(kps, 'keypoint_confidence', None)
                if kp_conf is None:
                    kp_conf = kps.confidence
                conf = kp_conf[0] if kp_conf is not None else np.ones(len(xy))
                valid = (xy[:, 0] > 1) & (xy[:, 1] > 1) & (conf > kp_conf_thresh)
                active_indices = np.where(valid)[0]
                active_pts = xy[valid].astype(np.float32).reshape(-1, 1, 2)
            else:
                active_pts = None
                active_indices = None
        else:
            kp_source = 'OPTICAL_FLOW'
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, curr_gray, active_pts, None, **LK_PARAMS
            )
            if next_pts is not None and status is not None:
                ok = status.flatten() == 1
                in_bounds = (
                    (next_pts[:, 0, 0] >= 0) & (next_pts[:, 0, 0] < w) &
                    (next_pts[:, 0, 1] >= 0) & (next_pts[:, 0, 1] < h)
                )
                keep = ok & in_bounds
                active_pts = next_pts[keep]
                active_indices = active_indices[keep]
            else:
                active_pts = None
                active_indices = None

        prev_gray = curr_gray

        # Construir homografia (ViewTransformer) com fallback para a última válida
        transformer = last_transformer
        if active_pts is not None and len(active_pts) >= 4:
            try:
                transformer = ViewTransformer(
                    source=active_pts.reshape(-1, 2).astype(np.float32),
                    target=np.array(CONFIG.vertices)[active_indices].astype(np.float32),
                )
                last_transformer = transformer
            except Exception as e:
                print(f'[Frame {frame_idx}] Erro ViewTransformer: {e}')

        # ---------------------------------------------------------
        # 2. JOGADORES (deteção + BoT-SORT) e CLASSIFICAÇÃO DE EQUIPAS
        # ---------------------------------------------------------
        player_res = player_model.track(
            frame,
            imgsz=player_imgsz,
            conf=0.15,
            persist=True,
            tracker=BOTSORT_CONFIG_PATH,
            verbose=False,
        )[0]
        detections = sv.Detections.from_ultralytics(player_res)
        if detections.tracker_id is not None:
            detections = detections[detections.tracker_id != -1]

        players = detections[detections.class_id == PLAYER_CLASS_ID]
        players = team_classifier.assign_team(frame, players, masks=None)

        if hasattr(players, 'team_id') and players.team_id is not None:
            players_team_id = np.where(players.team_id == -1, 0, players.team_id)
        else:
            players_team_id = np.array([], dtype=int)

        goalkeepers = detections[detections.class_id == GOALKEEPER_CLASS_ID]
        referees = detections[detections.class_id == REFEREE_CLASS_ID]

        detections_merged = sv.Detections.merge([players, goalkeepers, referees])
        merged_team_ids = np.concatenate([
            players_team_id,
            np.full(len(goalkeepers), -1, dtype=int),
            np.full(len(referees), -1, dtype=int),
        ])

        color_lookup = []
        for i in range(len(detections_merged)):
            team_id = merged_team_ids[i]
            if team_id != -1:
                color_lookup.append(team_id)
            else:
                class_id = detections_merged.class_id[i]
                if class_id == GOALKEEPER_CLASS_ID:
                    color_lookup.append(2)
                elif class_id == REFEREE_CLASS_ID:
                    color_lookup.append(3)
                else:
                    color_lookup.append(0)
        color_lookup = np.array(color_lookup)

        # ---------------------------------------------------------
        # 3. VELOCIDADES E VALIDAÇÃO DE POSIÇÕES EM CAMPO (m -> km/h)
        # ---------------------------------------------------------
        pitch_coords_m = None
        if transformer is not None and len(detections_merged) > 0:
            feet_xy = detections_merged.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            # CONFIG.vertices está em centímetros -> dividir por 100 para metros
            pitch_coords_m = transformer.transform_points(points=feet_xy) / 100.0

        labels = []
        frame_invalid_count = 0

        for i in range(len(detections_merged)):
            tid = int(detections_merged.tracker_id[i]) if detections_merged.tracker_id is not None else -1
            team_id = merged_team_ids[i]

            if team_id != -1:
                role = 'T0' if team_id == 0 else 'T1'
            elif detections_merged.class_id[i] == GOALKEEPER_CLASS_ID:
                role = 'GK'
            elif detections_merged.class_id[i] == REFEREE_CLASS_ID:
                role = 'REF'
            else:
                role = '?'

            if tid != -1:
                player_role[tid] = role

            speed_str = ''
            if pitch_coords_m is None:
                speed_str = ' | SEM_HOMO'
            elif tid != -1:
                curr_pos = pitch_coords_m[i]
                if tid in last_valid_pos:
                    prev_frame, prev_pos = last_valid_pos[tid]
                    dt_sec = (frame_idx - prev_frame) / fps_video
                    if dt_sec > 0:
                        dist_m = float(np.linalg.norm(curr_pos - prev_pos))
                        inst_speed_kmh = (dist_m / dt_sec) * 3.6

                        if inst_speed_kmh > MAX_REALISTIC_SPEED_KMH:
                            # Posição invalidada: não atualiza last_valid_pos
                            invalidated_total += 1
                            frame_invalid_count += 1
                            invalidated_by_player[tid] = invalidated_by_player.get(tid, 0) + 1
                            speed_str = f' | INV ({inst_speed_kmh:.0f}km/h)'
                        else:
                            last_valid_pos[tid] = (frame_idx, curr_pos)
                            if tid not in speed_history:
                                speed_history[tid] = deque(maxlen=5)
                            speed_history[tid].append(inst_speed_kmh)
                            smooth_speed = float(np.mean(speed_history[tid]))
                            speed_str = f' | {smooth_speed:.1f}km/h'

                            if smooth_speed > max_speed_by_player.get(tid, 0.0):
                                max_speed_by_player[tid] = smooth_speed
                else:
                    last_valid_pos[tid] = (frame_idx, curr_pos)
                    speed_str = ' | 0.0km/h'

            labels.append(f'{tid} ({role}){speed_str}')

        # ---------------------------------------------------------
        # 4. DESENHO
        # ---------------------------------------------------------
        annotated = frame.copy()
        annotated = ELLIPSE_ANNOTATOR.annotate(
            annotated, detections_merged, custom_color_lookup=color_lookup
        )
        annotated = ELLIPSE_LABEL_ANNOTATOR.annotate(
            annotated, detections_merged, labels=labels, custom_color_lookup=color_lookup
        )

        # Desenhar keypoints (Verde = YOLO, Ciano = Optical Flow)
        kp_color = (0, 255, 0) if kp_source == 'YOLO' else (255, 255, 0)
        if active_pts is not None:
            for pt, idx in zip(active_pts, active_indices):
                x, y = int(pt[0, 0]), int(pt[0, 1])
                cv2.circle(annotated, (x, y), 6, kp_color, -1)
                cv2.putText(
                    annotated, str(idx), (x + 8, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, kp_color, 1, cv2.LINE_AA
                )

        dt = time.perf_counter() - t0
        fps_buffer.append(dt)
        fps = 1.0 / np.mean(fps_buffer)

        hud = (
            f'Frame {frame_idx} | FPS: {fps:.1f} | Pitch: {kp_source} '
            f'({len(active_pts) if active_pts is not None else 0} kps) | '
            f'Invalidadas: {frame_invalid_count} (Total: {invalidated_total})'
        )
        cv2.putText(annotated, hud, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, kp_color, 2, cv2.LINE_AA)

        cv2.imshow(window_name, annotated)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f'\nTerminado. Total de posições invalidadas (>{MAX_REALISTIC_SPEED_KMH} km/h): {invalidated_total}')
    print('\n=== Velocidade Máxima por Entidade ===')
    print(f'{"ID":>5} | {"Tipo":<13} | {"Equipa":<6} | {"Vel. Máx (km/h)":>15} | {"Invalidadas":>11}')
    print('-' * 62)

    for tid, max_spd in sorted(max_speed_by_player.items(), key=lambda x: x[1], reverse=True):
        role = player_role.get(tid, '?')
        if role in ('T0', 'T1'):
            tipo = 'Jogador'
            equipa = role
        elif role == 'GK':
            tipo = 'Guarda-Redes'
            equipa = '-'
        elif role == 'REF':
            tipo = 'Árbitro'
            equipa = '-'
        else:
            tipo = 'Desconhecido'
            equipa = '-'

        inv = invalidated_by_player.get(tid, 0)
        print(f'{tid:>5} | {tipo:<13} | {equipa:<6} | {max_spd:>15.2f} | {inv:>11}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source_video_path', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--pitch_every_n', type=int, default=10, help='Corre YOLO pitch a cada N frames')
    parser.add_argument('--player_imgsz', type=int, default=1024)
    args = parser.parse_args()

    run_test(
        source_video_path=args.source_video_path,
        device=args.device,
        pitch_every_n=args.pitch_every_n,
        player_imgsz=args.player_imgsz,
    )