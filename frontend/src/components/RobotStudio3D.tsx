import React, { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Camera, Crosshair, Eye, EyeOff, Move } from "lucide-react";
import type { AttentionSource, EpisodeStep, ObjectColor, SceneObject } from "../types";

export type CameraMode = "studio" | "overhead" | "wrist";

// Normalized VLM desk coords [0..1] <-> 3D studio world meters (Y-up, desk top at y = 0)
const DESK_W = 2.4;
const DESK_D = 2.2;
const BASE_POS: [number, number, number] = [0, 0, 1.38];
const SHOULDER_H = 0.32;
const L1 = 1.52;
const L2 = 1.46;
const LIFT_SCALE = 1.38;

function normToWorldXZ(nx: number, ny: number): [number, number] {
  return [(nx - 0.5) * DESK_W, (ny - 0.52) * DESK_D];
}

function worldXZToNorm(wx: number, wz: number): [number, number] {
  const nx = Math.max(0.16, Math.min(0.84, wx / DESK_W + 0.5));
  const ny = Math.max(0.26, Math.min(0.80, wz / DESK_D + 0.52));
  return [Number(nx.toFixed(3)), Number(ny.toFixed(3))];
}

function normZToWorldY(nz: number): number {
  return Math.max(0.16, 0.19 + (nz - 0.20) * LIFT_SCALE);
}

const PIGMENT: Record<ObjectColor, string> = {
  red: "#C63D34",
  blue: "#2B5B9A",
  green: "#2B7A56",
  yellow: "#CFA020",
};

const DARK_PIGMENT: Record<ObjectColor, string> = {
  red: "#6D1C17",
  blue: "#163358",
  green: "#15422D",
  yellow: "#75590D",
};

function solveArmIK(targetWrist: THREE.Vector3): {
  yaw: number;
  shoulderPos: THREE.Vector3;
  elbowPos: THREE.Vector3;
  wristPos: THREE.Vector3;
} {
  const shoulderPos = new THREE.Vector3(BASE_POS[0], SHOULDER_H, BASE_POS[2]);
  const dx = targetWrist.x - shoulderPos.x;
  const dz = targetWrist.z - shoulderPos.z;
  const yaw = Math.atan2(dx, dz);

  const horiz = Math.hypot(dx, dz);
  const dy = targetWrist.y - shoulderPos.y;
  const rawDist = Math.hypot(horiz, dy);
  const maxReach = L1 + L2 - 0.04;
  const dist = Math.max(0.28, Math.min(maxReach, rawDist));

  const cosA = THREE.MathUtils.clamp((L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist), -1, 1);
  const alpha = Math.acos(cosA);
  const elev = Math.atan2(dy, horiz);
  // Elbow-up configuration
  const shoulderAngle = elev + alpha;

  const dirX = horiz > 1e-4 ? dx / horiz : 0;
  const dirZ = horiz > 1e-4 ? dz / horiz : -1;

  const elbowHoriz = Math.cos(shoulderAngle) * L1;
  const elbowY = shoulderPos.y + Math.sin(shoulderAngle) * L1;
  const elbowPos = new THREE.Vector3(
    shoulderPos.x + dirX * elbowHoriz,
    elbowY,
    shoulderPos.z + dirZ * elbowHoriz
  );

  // Clamp wrist if beyond maxReach
  const scale = rawDist > maxReach ? maxReach / rawDist : 1;
  const wristPos = new THREE.Vector3(
    shoulderPos.x + dx * scale,
    shoulderPos.y + dy * scale,
    shoulderPos.z + dz * scale
  );

  return { yaw, shoulderPos, elbowPos, wristPos };
}

function BeamBetween({
  start,
  end,
  radius = 0.045,
  color = "#E5E2DA",
}: {
  start: THREE.Vector3;
  end: THREE.Vector3;
  radius?: number;
  color?: string;
}) {
  const { mid, len, quat } = useMemo(() => {
    const dir = new THREE.Vector3().subVectors(end, start);
    const length = Math.max(0.01, dir.length());
    const midpoint = new THREE.Vector3().addVectors(start, end).multiplyScalar(0.5);
    const q = new THREE.Quaternion().setFromUnitVectors(
      new THREE.Vector3(0, 1, 0),
      dir.clone().normalize()
    );
    return { mid: midpoint, len: length, quat: q };
  }, [start, end]);

  return (
    <group position={mid} quaternion={quat}>
      <mesh castShadow receiveShadow>
        <cylinderGeometry args={[radius * 0.88, radius, len, 18]} />
        <meshStandardMaterial color={color} metalness={0.35} roughness={0.34} />
      </mesh>
      <mesh>
        <boxGeometry args={[radius * 0.65, len * 0.78, radius * 2.08]} />
        <meshStandardMaterial color="#2C2F33" metalness={0.5} roughness={0.42} />
      </mesh>
    </group>
  );
}

function DeskObject3D({
  obj,
  selected,
  onSelect,
}: {
  obj: SceneObject;
  selected: boolean;
  onSelect: (id: string) => void;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const [wx, wz] = normToWorldXZ(obj.x, obj.y);
  const liftY = (obj.z_lift ?? 0) * LIFT_SCALE;

  const bowlGeo = useMemo(() => {
    const pts = [
      new THREE.Vector2(0.0, 0.0),
      new THREE.Vector2(0.11, 0.0),
      new THREE.Vector2(0.17, 0.06),
      new THREE.Vector2(0.185, 0.13),
      new THREE.Vector2(0.165, 0.13),
      new THREE.Vector2(0.145, 0.055),
      new THREE.Vector2(0.09, 0.02),
      new THREE.Vector2(0.0, 0.02),
    ];
    return new THREE.LatheGeometry(pts, 32);
  }, []);

  useEffect(() => () => bowlGeo.dispose(), [bowlGeo]);

  useFrame((_, delta) => {
    if (!groupRef.current) return;
    const speed = 10;
    groupRef.current.position.x = THREE.MathUtils.damp(groupRef.current.position.x, wx, speed, delta);
    groupRef.current.position.y = THREE.MathUtils.damp(groupRef.current.position.y, liftY, speed, delta);
    groupRef.current.position.z = THREE.MathUtils.damp(groupRef.current.position.z, wz, speed, delta);
  });

  const color = PIGMENT[obj.color];
  const dark = DARK_PIGMENT[obj.color];

  return (
    <group
      ref={groupRef}
      position={[wx, liftY, wz]}
      onClick={(e) => {
        e.stopPropagation();
        onSelect(obj.id);
      }}
    >
      {obj.shape === "cup" && (
        <group>
          {/* Ceramic mug cylinder */}
          <mesh position={[0, 0.115, 0]} castShadow receiveShadow>
            <cylinderGeometry args={[0.105, 0.095, 0.23, 32]} />
            <meshStandardMaterial color={color} roughness={0.28} metalness={0.05} />
          </mesh>
          {/* Lip rim */}
          <mesh position={[0, 0.23, 0]} rotation={[Math.PI / 2, 0, 0]} castShadow>
            <torusGeometry args={[0.098, 0.011, 14, 32]} />
            <meshStandardMaterial color={color} roughness={0.22} metalness={0.05} />
          </mesh>
          {/* Interior cavity */}
          <mesh position={[0, 0.228, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <circleGeometry args={[0.088, 28]} />
            <meshStandardMaterial color={dark} roughness={0.85} />
          </mesh>
          {/* Mug handle */}
          <mesh position={[0.11, 0.12, 0]} rotation={[0, 0, -Math.PI / 2]} castShadow>
            <torusGeometry args={[0.058, 0.016, 12, 24, Math.PI]} />
            <meshStandardMaterial color={color} roughness={0.28} metalness={0.05} />
          </mesh>
        </group>
      )}

      {obj.shape === "block" && (
        <mesh position={[0, 0.10, 0]} castShadow receiveShadow>
          <boxGeometry args={[0.21, 0.20, 0.21]} />
          <meshStandardMaterial color={color} roughness={0.42} metalness={0.04} />
        </mesh>
      )}

      {obj.shape === "bowl" && (
        <mesh geometry={bowlGeo} castShadow receiveShadow>
          <meshStandardMaterial color={color} roughness={0.3} metalness={0.05} side={THREE.DoubleSide} />
        </mesh>
      )}

      {selected && (
        <mesh position={[0, 0.008 - liftY, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.18, 0.21, 36]} />
          <meshBasicMaterial color="#C84B24" />
        </mesh>
      )}
    </group>
  );
}

function ArticulatedArm3D({
  step,
  trail,
  wristTargetRef,
}: {
  step: EpisodeStep | null;
  trail: Array<[number, number, number]>;
  wristTargetRef: React.MutableRefObject<THREE.Vector3>;
}) {
  const [smooth, setSmooth] = useState(() => ({
    x: 0,
    y: 1.04,
    z: 0.70,
    grip: 0.9,
    contact: 0,
  }));

  const target = useMemo(() => {
    if (!step) return { x: 0, y: 1.04, z: 0.70, grip: 0.9, contact: 0 };
    const [wx, wz] = normToWorldXZ(step.arm.x, step.arm.y);
    return {
      x: wx,
      y: normZToWorldY(step.arm.z),
      z: wz,
      grip: step.arm.gripper,
      contact: step.arm.contact,
    };
  }, [step]);

  const smoothRef = useRef(smooth);
  const frameCounter = useRef(0);

  useFrame((_, delta) => {
    const s = smoothRef.current;
    const damp = 9.5;
    const nx = THREE.MathUtils.damp(s.x, target.x, damp, delta);
    const ny = THREE.MathUtils.damp(s.y, target.y, damp, delta);
    const nz = THREE.MathUtils.damp(s.z, target.z, damp, delta);
    const ng = THREE.MathUtils.damp(s.grip, target.grip, damp, delta);

    const changed =
      Math.abs(nx - s.x) > 0.0008 ||
      Math.abs(ny - s.y) > 0.0008 ||
      Math.abs(nz - s.z) > 0.0008 ||
      Math.abs(ng - s.grip) > 0.001 ||
      target.contact !== s.contact;

    s.x = nx;
    s.y = ny;
    s.z = nz;
    s.grip = ng;
    s.contact = target.contact;
    wristTargetRef.current.set(nx, ny, nz);

    frameCounter.current += 1;
    if (changed || frameCounter.current % 20 === 0) {
      setSmooth({ ...s });
    }
  });

  // Wrist pivot sits 0.22m above gripper finger tips
  const wristPivot = useMemo(() => new THREE.Vector3(smooth.x, smooth.y + 0.18, smooth.z), [smooth.x, smooth.y, smooth.z]);
  const ik = useMemo(() => solveArmIK(wristPivot), [wristPivot]);

  // Gripper finger half-spacing
  const jawHalf = 0.052 + smooth.grip * 0.105;
  const holding = smooth.contact > 0.5;

  // 3D Trajectory curve geometry (properly disposed on updates)
  const trailLineObj = useMemo(() => {
    if (trail.length < 2) return null;
    const pts = trail.map(([tx, ty, tz]) => {
      const [wx, wz] = normToWorldXZ(tx, ty);
      return new THREE.Vector3(wx, normZToWorldY(tz), wz);
    });
    const geom = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({ color: "#28598A", transparent: true, opacity: 0.55 });
    return new THREE.Line(geom, mat);
  }, [trail]);

  useEffect(() => {
    return () => {
      if (trailLineObj) {
        trailLineObj.geometry.dispose();
        (trailLineObj.material as THREE.Material).dispose();
      }
    };
  }, [trailLineObj]);

  return (
    <group>
      {/* Heavy Machined Base Pedestal */}
      <group position={BASE_POS}>
        <mesh position={[0, 0.03, 0]} castShadow receiveShadow>
          <cylinderGeometry args={[0.24, 0.27, 0.06, 32]} />
          <meshStandardMaterial color="#232528" metalness={0.65} roughness={0.35} />
        </mesh>
        {/* Rotating Turret */}
        <group rotation={[0, ik.yaw, 0]}>
          <mesh position={[0, 0.16, 0]} castShadow receiveShadow>
            <cylinderGeometry args={[0.15, 0.17, 0.20, 28]} />
            <meshStandardMaterial color="#D8D5CD" metalness={0.35} roughness={0.35} />
          </mesh>
          <mesh position={[0, SHOULDER_H, 0]} rotation={[0, 0, Math.PI / 2]} castShadow>
            <cylinderGeometry args={[0.095, 0.095, 0.21, 24]} />
            <meshStandardMaterial color="#25282C" metalness={0.6} roughness={0.35} />
          </mesh>
          {/* Braun terracotta servo collar */}
          <mesh position={[0, 0.265, 0]}>
            <cylinderGeometry args={[0.154, 0.154, 0.018, 28]} />
            <meshStandardMaterial color="#C84B24" roughness={0.4} metalness={0.15} />
          </mesh>
        </group>
      </group>

      {/* Upper Arm Link */}
      <BeamBetween start={ik.shoulderPos} end={ik.elbowPos} radius={0.056} color="#E5E2DA" />

      {/* Elbow Actuator Drum */}
      <mesh position={ik.elbowPos} castShadow>
        <sphereGeometry args={[0.082, 24, 24]} />
        <meshStandardMaterial color="#26282C" metalness={0.55} roughness={0.35} />
      </mesh>

      {/* Forearm Link */}
      <BeamBetween start={ik.elbowPos} end={ik.wristPos} radius={0.045} color="#ECE9E1" />

      {/* Vertical Wrist Assembly & Parallel Gripper */}
      <group position={[ik.wristPos.x, ik.wristPos.y, ik.wristPos.z]}>
        {/* Wrist Joint */}
        <mesh castShadow>
          <cylinderGeometry args={[0.062, 0.058, 0.11, 24]} />
          <meshStandardMaterial color="#25282C" metalness={0.6} roughness={0.32} />
        </mesh>
        {/* Wrist Status Ring (Teal when holding contact, Terracotta when active) */}
        <mesh position={[0, -0.04, 0]}>
          <cylinderGeometry args={[0.065, 0.065, 0.016, 24]} />
          <meshStandardMaterial color={holding ? "#1A6B5C" : "#C84B24"} roughness={0.35} />
        </mesh>
        {/* Wrist Camera Optic Module */}
        <mesh position={[0, -0.075, 0.045]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.024, 0.024, 0.022, 18]} />
          <meshStandardMaterial color="#141618" metalness={0.8} roughness={0.2} />
        </mesh>
        {/* Gripper Crossbar */}
        <mesh position={[0, -0.10, 0]} castShadow>
          <boxGeometry args={[jawHalf * 2 + 0.07, 0.036, 0.062]} />
          <meshStandardMaterial color="#303338" metalness={0.55} roughness={0.38} />
        </mesh>
        {/* Left Jaw */}
        <group position={[-jawHalf, -0.185, 0]}>
          <mesh castShadow>
            <boxGeometry args={[0.024, 0.15, 0.046]} />
            <meshStandardMaterial color="#D8D5CE" metalness={0.4} roughness={0.32} />
          </mesh>
          <mesh position={[0.013, -0.015, 0]}>
            <boxGeometry args={[0.008, 0.105, 0.042]} />
            <meshStandardMaterial color={holding ? "#1A6B5C" : "#1C1E21"} roughness={0.85} />
          </mesh>
        </group>
        {/* Right Jaw */}
        <group position={[jawHalf, -0.185, 0]}>
          <mesh castShadow>
            <boxGeometry args={[0.024, 0.15, 0.046]} />
            <meshStandardMaterial color="#D8D5CE" metalness={0.4} roughness={0.32} />
          </mesh>
          <mesh position={[-0.013, -0.015, 0]}>
            <boxGeometry args={[0.008, 0.105, 0.042]} />
            <meshStandardMaterial color={holding ? "#1A6B5C" : "#1C1E21"} roughness={0.85} />
          </mesh>
        </group>
      </group>

      {/* 3D Wrist Trajectory Line */}
      {trailLineObj && <primitive object={trailLineObj} />}
    </group>
  );
}

function AttentionOverlay3D({
  grid,
  attendedXY,
  matchConf,
  isHold,
  tintColor,
}: {
  grid: number[][];
  attendedXY: [number, number];
  matchConf: number;
  isHold: boolean;
  tintColor: string;
}) {
  const maxVal = useMemo(() => Math.max(0.001, ...grid.flat()), [grid]);
  const cellW = DESK_W / 8;
  const cellD = DESK_D / 8;
  const [tx, tz] = normToWorldXZ(attendedXY[0], attendedXY[1]);
  const targetFound = matchConf >= 0.45 && !isHold;

  return (
    <group position={[0, 0.004, 0]}>
      {grid.map((row, r) =>
        row.map((val, c) => {
          const norm = Math.pow(val / maxVal, 1.45);
          if (norm < 0.08) return null;
          const x = -DESK_W / 2 + (c + 0.5) * cellW;
          const z = -DESK_D / 2 + (r + 0.5) * cellD;
          return (
            <mesh key={`${r}-${c}`} position={[x, 0, z]} rotation={[-Math.PI / 2, 0, 0]}>
              <planeGeometry args={[cellW * 0.92, cellD * 0.92]} />
              <meshBasicMaterial color={tintColor} transparent opacity={norm * 0.46} depthWrite={false} />
            </mesh>
          );
        })
      )}

      {targetFound && (
        <group position={[tx, 0.006, tz]} rotation={[-Math.PI / 2, 0, 0]}>
          <mesh>
            <ringGeometry args={[0.175, 0.195, 36]} />
            <meshBasicMaterial color="#1A6B5C" transparent opacity={0.85} />
          </mesh>
        </group>
      )}
    </group>
  );
}

function CameraRig({
  mode,
  wristTargetRef,
}: {
  mode: CameraMode;
  wristTargetRef: React.MutableRefObject<THREE.Vector3>;
}) {
  const { camera } = useThree();
  const prevMode = useRef<CameraMode>(mode);
  const lookAtVec = useRef(new THREE.Vector3(0, 0.16, 0.05));

  useFrame((_, delta) => {
    const cam = camera as THREE.PerspectiveCamera;
    if (mode === "wrist") {
      const w = wristTargetRef.current;
      // Mounted directly beneath the gripper crossbar looking straight down between the jaws
      const desiredPos = new THREE.Vector3(w.x, Math.max(0.24, w.y + 0.05), w.z + 0.03);
      const desiredLook = new THREE.Vector3(w.x, 0.0, w.z - 0.01);
      cam.position.lerp(desiredPos, Math.min(1, delta * 12));
      lookAtVec.current.lerp(desiredLook, Math.min(1, delta * 12));
      cam.lookAt(lookAtVec.current);
      if (Math.abs(cam.fov - 62) > 0.2) {
        cam.fov = THREE.MathUtils.damp(cam.fov, 62, 8, delta);
        cam.updateProjectionMatrix();
      }
    } else if (mode === "overhead") {
      const desiredPos = new THREE.Vector3(0, 3.35, 0.12);
      const desiredLook = new THREE.Vector3(0, 0, 0.02);
      cam.position.lerp(desiredPos, Math.min(1, delta * 8));
      lookAtVec.current.lerp(desiredLook, Math.min(1, delta * 8));
      cam.lookAt(lookAtVec.current);
      if (Math.abs(cam.fov - 44) > 0.2) {
        cam.fov = THREE.MathUtils.damp(cam.fov, 44, 8, delta);
        cam.updateProjectionMatrix();
      }
    } else if (prevMode.current !== "studio") {
      cam.position.set(1.92, 1.98, 2.38);
      cam.lookAt(0, 0.22, 0.06);
      cam.fov = 42;
      cam.updateProjectionMatrix();
    }
    prevMode.current = mode;
  });

  if (mode !== "studio") return null;
  return (
    <OrbitControls
      makeDefault
      enableDamping
      dampingFactor={0.08}
      minDistance={1.5}
      maxDistance={5.5}
      maxPolarAngle={Math.PI / 2 - 0.06}
      target={[0, 0.2, 0.06]}
    />
  );
}

type Props = {
  baseObjects: SceneObject[];
  step: EpisodeStep | null;
  armTrail3D: Array<[number, number, number]>;
  attentionSource: AttentionSource;
  onAttentionSourceChange: (src: AttentionSource) => void;
  onRepositionObjects: (next: SceneObject[]) => void;
};

export default function RobotStudio3D({
  baseObjects,
  step,
  armTrail3D,
  attentionSource,
  onAttentionSourceChange,
  onRepositionObjects,
}: Props) {
  const [cameraMode, setCameraMode] = useState<CameraMode>("studio");
  const [showAttn, setShowAttn] = useState(true);
  const [selectedObjId, setSelectedObjId] = useState<string | null>(null);
  const wristTargetRef = useRef(new THREE.Vector3(0, 1.04, 0.70));

  const displayObjects = step?.objects ?? baseObjects;

  let activeGrid: number[][] | undefined = step?.attention_map;
  if (step) {
    if (attentionSource.kind === "head") {
      activeGrid = step.head_attention_maps[attentionSource.index] ?? step.attention_map;
    } else if (attentionSource.kind === "token") {
      activeGrid = step.tokens[attentionSource.index]?.attention_map ?? step.attention_map;
    }
  }

  const attnTint =
    attentionSource.kind === "token"
      ? "#C84B24"
      : attentionSource.kind === "head" && attentionSource.index === 1
      ? "#B47412"
      : "#28598A";

  function handleDeskClick(e: ThreeEvent<MouseEvent>) {
    if (!selectedObjId) return;
    e.stopPropagation();
    const [nx, ny] = worldXZToNorm(e.point.x, e.point.z);
    const updated = baseObjects.map((o) =>
      o.id === selectedObjId ? { ...o, x: nx, y: ny, z_lift: 0 } : o
    );
    setSelectedObjId(null);
    onRepositionObjects(updated);
  }

  const confPct = step ? Math.round(step.match_confidence * 100) : 0;
  const distToTarget = step
    ? Math.hypot(step.attended_xy[0] - step.arm.x, step.attended_xy[1] - step.arm.y)
    : 0;

  return (
    <div className="pane-inner">
      <div className="pane-header">
        <div className="pane-title-block">
          <span className="pane-index">01</span>
          <h2>Physical Workspace &amp; Perception</h2>
        </div>

        <div className="seg-group" role="group" aria-label="3D camera perspective">
          {(
            [
              ["studio", "3D Studio"],
              ["overhead", "Overhead Cam"],
              ["wrist", "Wrist POV"],
            ] as Array<[CameraMode, string]>
          ).map(([id, label]) => (
            <button
              type="button"
              key={id}
              className={cameraMode === id ? "active" : ""}
              onClick={() => setCameraMode(id)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Interactive 3D WebGL Canvas */}
      <div className="studio-viewport">
        <Canvas
          shadows
          dpr={[1, 2]}
          camera={{ position: [1.92, 1.98, 2.38], fov: 42, near: 0.05, far: 30 }}
        >
          <color attach="background" args={["#EFECE5"]} />
          <hemisphereLight args={["#FFFDF8", "#BFB8AA", 0.95]} />
          <directionalLight
            position={[2.8, 4.6, 2.4]}
            intensity={1.35}
            castShadow
            shadow-mapSize={[1024, 1024]}
            shadow-camera-left={-2.2}
            shadow-camera-right={2.2}
            shadow-camera-top={2.2}
            shadow-camera-bottom={-2.2}
            shadow-bias={-0.0005}
          />
          <directionalLight position={[-2.5, 2.2, -1.8]} intensity={0.38} color="#DCE8F7" />

          {/* Studio Architectural Desk */}
          <group>
            <mesh position={[0, -0.035, 0]} receiveShadow onClick={handleDeskClick}>
              <boxGeometry args={[DESK_W + 0.16, 0.07, DESK_D + 0.16]} />
              <meshStandardMaterial color="#DDD3C2" roughness={0.78} metalness={0.02} />
            </mesh>
            {/* Desk Frame Lip */}
            <mesh position={[0, -0.085, 0]}>
              <boxGeometry args={[DESK_W + 0.10, 0.03, DESK_D + 0.10]} />
              <meshStandardMaterial color="#2D2F33" roughness={0.6} metalness={0.35} />
            </mesh>
            {/* Subtle Technical Reference Grid */}
            <gridHelper args={[DESK_W, 8, "#B8AE9D", "#CBC2B2"]} position={[0, 0.002, 0]} />
          </group>

          {/* VLM Spatial Cross-Attention Projected onto Desk */}
          {showAttn && step && activeGrid && (
            <AttentionOverlay3D
              grid={activeGrid}
              attendedXY={step.attended_xy}
              matchConf={step.match_confidence}
              isHold={step.phase === "HOLD"}
              tintColor={attnTint}
            />
          )}

          {/* 3D Tabletop Objects */}
          {displayObjects.map((obj) => (
            <DeskObject3D
              key={obj.id}
              obj={obj}
              selected={selectedObjId === obj.id}
              onSelect={(id) => setSelectedObjId((prev) => (prev === id ? null : id))}
            />
          ))}

          {/* 3D Articulated Robotic Arm */}
          <ArticulatedArm3D step={step} trail={armTrail3D} wristTargetRef={wristTargetRef} />

          <CameraRig mode={cameraMode} wristTargetRef={wristTargetRef} />
        </Canvas>

        {/* Minimal Scientific Telemetry Overlay (Zero Clutter) */}
        <div className="viewport-hud-top">
          <span className="hud-tag">
            <Camera size={11} />
            {cameraMode === "wrist"
              ? "WRIST CAM (EYE-IN-HAND)"
              : cameraMode === "overhead"
              ? "OVERHEAD VLM CAM"
              : "ORBIT · SCROLL ZOOM"}
          </span>
          {step && (
            <span className="hud-tag mono">
              MATCH {confPct}% · Z {step.arm.z.toFixed(2)} · ΔXY {distToTarget.toFixed(2)}
            </span>
          )}
        </div>

        <div className="viewport-hud-bottom">
          <button type="button" className="hud-btn" onClick={() => setShowAttn((s) => !s)}>
            {showAttn ? <Eye size={12} /> : <EyeOff size={12} />}
            {showAttn ? "Attention overlay" : "Overlay hidden"}
          </button>

          {selectedObjId ? (
            <span className="hud-hint active">
              <Move size={11} /> Click anywhere on the desk to move object
            </span>
          ) : (
            <span className="hud-hint">Click any object on desk to reposition</span>
          )}
        </div>
      </div>

      {/* Per-Word & Per-Head Spatial Attention Bar */}
      {step && (
        <div className="subtoolbar">
          <span className="sub-label">
            <Crosshair size={11} /> Cross-Attention Map
          </span>
          <div className="token-tabs">
            <button
              type="button"
              className={attentionSource.kind === "combined" ? "active" : ""}
              onClick={() => onAttentionSourceChange({ kind: "combined" })}
            >
              Combined
            </button>
            <button
              type="button"
              className={attentionSource.kind === "head" && attentionSource.index === 0 ? "active" : ""}
              onClick={() => onAttentionSourceChange({ kind: "head", index: 0 })}
            >
              Head 1
            </button>
            <button
              type="button"
              className={attentionSource.kind === "head" && attentionSource.index === 1 ? "active" : ""}
              onClick={() => onAttentionSourceChange({ kind: "head", index: 1 })}
            >
              Head 2
            </button>
            {step.tokens.slice(0, 4).map((tok, i) => (
              <button
                type="button"
                key={`${tok.word}-${i}`}
                className={attentionSource.kind === "token" && attentionSource.index === i ? "active word" : "word"}
                onClick={() => onAttentionSourceChange({ kind: "token", index: i })}
                title={`Token weight ${Math.round(tok.weight * 100)}% — click to project this word's spatial attention onto the 3D desk`}
              >
                “{tok.word}” <em>{Math.round(tok.weight * 100)}%</em>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Editorial Narrative Caption for Current Step */}
      <p className="editorial-caption">
        {step?.explanation ?? "Running closed-loop Vision-Language-Action rollout…"}
      </p>
    </div>
  );
}
