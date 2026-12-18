import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Camera, Crosshair, Eye, EyeOff, Move, ScanEye } from "lucide-react";
import type { AttentionSource, EpisodeStep, ObjectColor, SceneObject } from "../types";
import { GlossaryTerm } from "./GlossaryTerm";

export type CameraMode = "studio" | "overhead" | "wrist";

// Normalized VLM desk coords [0..1] <-> 3D studio world meters (Y-up, desk top at y = 0)
const DESK_W = 2.4;
const DESK_D = 2.2;
const BASE_POS: [number, number, number] = [0, 0, 1.38];
const SHOULDER_H = 0.32;
const L1 = 1.52;
const L2 = 1.46;
const LIFT_SCALE = 1.38;
const UP_VEC = new THREE.Vector3(0, 1, 0);

function normToWorldXZ(nx: number, ny: number): [number, number] {
  return [(nx - 0.5) * DESK_W, (ny - 0.52) * DESK_D];
}

function worldXZToNorm(wx: number, wz: number): [number, number] {
  const nx = Math.max(0.16, Math.min(0.84, wx / DESK_W + 0.5));
  const ny = Math.max(0.26, Math.min(0.8, wz / DESK_D + 0.52));
  return [Number(nx.toFixed(3)), Number(ny.toFixed(3))];
}

function normZToWorldY(nz: number): number {
  return Math.max(0.16, 0.19 + (nz - 0.2) * LIFT_SCALE);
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
  const minReach = 0.28;
  const dist = Math.max(minReach, Math.min(maxReach, rawDist));

  const cosA = THREE.MathUtils.clamp((L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist), -1, 1);
  const alpha = Math.acos(cosA);
  const elev = Math.atan2(dy, horiz);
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

  // Clamp wrist consistently at BOTH maxReach and minReach so L2 never stretches
  let scale = 1;
  if (rawDist > maxReach) scale = maxReach / rawDist;
  else if (rawDist < minReach && rawDist > 1e-4) scale = minReach / rawDist;

  const wristPos = new THREE.Vector3(
    shoulderPos.x + dx * scale,
    shoulderPos.y + dy * scale,
    shoulderPos.z + dz * scale
  );

  return { yaw, shoulderPos, elbowPos, wristPos };
}

function updateBeamTransform(
  group: THREE.Group,
  start: THREE.Vector3,
  end: THREE.Vector3,
  tmpDir: THREE.Vector3,
  tmpMid: THREE.Vector3,
  tmpQuat: THREE.Quaternion
) {
  tmpDir.subVectors(end, start);
  const len = Math.max(0.01, tmpDir.length());
  tmpMid.addVectors(start, end).multiplyScalar(0.5);
  tmpDir.normalize();
  tmpQuat.setFromUnitVectors(UP_VEC, tmpDir);
  group.position.copy(tmpMid);
  group.quaternion.copy(tmpQuat);
  group.scale.set(1, len, 1);
}

/** Crisp pixelated 32x32 Canvas displaying the EXACT 2D RGB tensor fed into SeqVLA. */
export function ModelEyeCanvas({
  b64,
  size = 84,
}: {
  b64?: string;
  size?: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !b64) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    try {
      const bin = atob(b64);
      const imgData = ctx.createImageData(32, 32);
      const out = imgData.data;
      for (let i = 0, j = 0; i < 32 * 32 * 3 && i < bin.length; i += 3, j += 4) {
        out[j] = bin.charCodeAt(i);
        out[j + 1] = bin.charCodeAt(i + 1);
        out[j + 2] = bin.charCodeAt(i + 2);
        out[j + 3] = 255;
      }
      ctx.putImageData(imgData, 0, 0);
    } catch {
      // Ignore malformed frame payload
    }
  }, [b64]);

  return (
    <canvas
      ref={canvasRef}
      width={32}
      height={32}
      style={{
        width: size,
        height: size,
        imageRendering: "pixelated",
        borderRadius: 2,
        display: "block",
      }}
      aria-label="Exact 32x32 RGB image fed to SeqVLA"
    />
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
  const ringRef = useRef<THREE.Mesh>(null);
  const [wx, wz] = normToWorldXZ(obj.x, obj.y);
  const liftY = (obj.z_lift ?? 0) * LIFT_SCALE;
  const targetRef = useRef({ wx, liftY, wz });
  targetRef.current = { wx, liftY, wz };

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

  // Set initial position ONLY on mount so React re-renders never clobber useFrame damping
  useLayoutEffect(() => {
    if (groupRef.current) {
      groupRef.current.position.set(wx, liftY, wz);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useFrame((_, delta) => {
    const g = groupRef.current;
    if (!g) return;
    const t = targetRef.current;
    const speed = 9.5;
    g.position.x = THREE.MathUtils.damp(g.position.x, t.wx, speed, delta);
    g.position.y = THREE.MathUtils.damp(g.position.y, t.liftY, speed, delta);
    g.position.z = THREE.MathUtils.damp(g.position.z, t.wz, speed, delta);
    if (ringRef.current) {
      ringRef.current.position.y = 0.008 - g.position.y;
    }
  });

  const color = PIGMENT[obj.color];
  const dark = DARK_PIGMENT[obj.color];

  return (
    <group
      ref={groupRef}
      onClick={(e) => {
        e.stopPropagation();
        onSelect(obj.id);
      }}
    >
      {obj.shape === "cup" && (
        <group>
          <mesh position={[0, 0.115, 0]} castShadow receiveShadow>
            <cylinderGeometry args={[0.105, 0.095, 0.23, 32]} />
            <meshStandardMaterial color={color} roughness={0.28} metalness={0.05} />
          </mesh>
          <mesh position={[0, 0.23, 0]} rotation={[Math.PI / 2, 0, 0]} castShadow>
            <torusGeometry args={[0.098, 0.011, 14, 32]} />
            <meshStandardMaterial color={color} roughness={0.22} metalness={0.05} />
          </mesh>
          <mesh position={[0, 0.228, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <circleGeometry args={[0.088, 28]} />
            <meshStandardMaterial color={dark} roughness={0.85} />
          </mesh>
          <mesh position={[0.11, 0.12, 0]} rotation={[0, 0, -Math.PI / 2]} castShadow>
            <torusGeometry args={[0.058, 0.016, 12, 24, Math.PI]} />
            <meshStandardMaterial color={color} roughness={0.28} metalness={0.05} />
          </mesh>
        </group>
      )}

      {obj.shape === "block" && (
        <mesh position={[0, 0.1, 0]} castShadow receiveShadow>
          <boxGeometry args={[0.21, 0.2, 0.21]} />
          <meshStandardMaterial color={color} roughness={0.42} metalness={0.04} />
        </mesh>
      )}

      {obj.shape === "bowl" && (
        <mesh geometry={bowlGeo} castShadow receiveShadow>
          <meshStandardMaterial
            color={color}
            roughness={0.3}
            metalness={0.05}
            side={THREE.DoubleSide}
          />
        </mesh>
      )}

      {selected && (
        <mesh ref={ringRef} position={[0, 0.008 - liftY, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.18, 0.21, 36]} />
          <meshBasicMaterial color="#C84B24" />
        </mesh>
      )}
    </group>
  );
}

/**
 * Fully ref-driven 3D robotic arm (ZERO React setState inside useFrame!).
 * Calibrated jaw geometry avoids cup/block interpenetration and bowl levitation.
 */
function ArticulatedArm3D({
  step,
  trail,
  ghostTrail,
  wristTargetRef,
}: {
  step: EpisodeStep | null;
  trail: Array<[number, number, number]>;
  ghostTrail: Array<[number, number, number]>;
  wristTargetRef: React.MutableRefObject<THREE.Vector3>;
}) {
  const turretRef = useRef<THREE.Group>(null);
  const upperBeamRef = useRef<THREE.Group>(null);
  const elbowRef = useRef<THREE.Mesh>(null);
  const foreBeamRef = useRef<THREE.Group>(null);
  const wristGroupRef = useRef<THREE.Group>(null);
  const crossbarRef = useRef<THREE.Mesh>(null);
  const leftJawRef = useRef<THREE.Group>(null);
  const rightJawRef = useRef<THREE.Group>(null);

  const smoothRef = useRef({ x: 0, y: 1.04, z: 0.7, grip: 0.9 });
  const tmpDir = useRef(new THREE.Vector3());
  const tmpMid = useRef(new THREE.Vector3());
  const tmpQuat = useRef(new THREE.Quaternion());
  const tmpPivot = useRef(new THREE.Vector3());

  const target = useMemo(() => {
    if (!step) return { x: 0, y: 1.04, z: 0.7, grip: 0.9 };
    const [wx, wz] = normToWorldXZ(step.arm.x, step.arm.y);
    return {
      x: wx,
      y: normZToWorldY(step.arm.z),
      z: wz,
      grip: step.arm.gripper,
    };
  }, [step]);

  // Teal holding status is driven strictly by physical object grasp (holding_id), NEVER latched push contact!
  const holding = Boolean(step?.arm.holding_id);

  useFrame((_, delta) => {
    const s = smoothRef.current;
    const damp = 9.5;
    s.x = THREE.MathUtils.damp(s.x, target.x, damp, delta);
    s.y = THREE.MathUtils.damp(s.y, target.y, damp, delta);
    s.z = THREE.MathUtils.damp(s.z, target.z, damp, delta);
    s.grip = THREE.MathUtils.damp(s.grip, target.grip, damp, delta);

    wristTargetRef.current.set(s.x, s.y, s.z);
    tmpPivot.current.set(s.x, s.y + 0.18, s.z);
    const ik = solveArmIK(tmpPivot.current);

    if (turretRef.current) turretRef.current.rotation.y = ik.yaw;
    if (upperBeamRef.current) {
      updateBeamTransform(
        upperBeamRef.current,
        ik.shoulderPos,
        ik.elbowPos,
        tmpDir.current,
        tmpMid.current,
        tmpQuat.current
      );
    }
    if (elbowRef.current) elbowRef.current.position.copy(ik.elbowPos);
    if (foreBeamRef.current) {
      updateBeamTransform(
        foreBeamRef.current,
        ik.elbowPos,
        ik.wristPos,
        tmpDir.current,
        tmpMid.current,
        tmpQuat.current
      );
    }
    if (wristGroupRef.current) wristGroupRef.current.position.copy(ik.wristPos);

    // Calibrated jaw clearance: cup r=0.105m (grip=0.22 -> inner pad 0.100m),
    // block half=0.105m (grip=0.36 -> inner pad 0.115m), bowl rim=0.185m (grip=0.54 -> 0.136m)
    const jawHalf = 0.088 + s.grip * 0.115;
    if (crossbarRef.current) crossbarRef.current.scale.x = jawHalf * 2 + 0.07;
    if (leftJawRef.current) leftJawRef.current.position.x = -jawHalf;
    if (rightJawRef.current) rightJawRef.current.position.x = jawHalf;
  });

  const trailLineObj = useMemo(() => {
    if (trail.length < 2) return null;
    const pts = trail.map(([tx, ty, tz]) => {
      const [wx, wz] = normToWorldXZ(tx, ty);
      return new THREE.Vector3(wx, normZToWorldY(tz), wz);
    });
    const geom = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({
      color: ghostTrail.length > 1 ? "#C84B24" : "#28598A",
      transparent: true,
      opacity: ghostTrail.length > 1 ? 0.85 : 0.55,
    });
    return new THREE.Line(geom, mat);
  }, [trail, ghostTrail.length]);

  const ghostLineObj = useMemo(() => {
    if (ghostTrail.length < 2) return null;
    const pts = ghostTrail.map(([tx, ty, tz]) => {
      const [wx, wz] = normToWorldXZ(tx, ty);
      return new THREE.Vector3(wx, normZToWorldY(tz), wz);
    });
    const geom = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineDashedMaterial({
      color: "#1A6B5C",
      dashSize: 0.07,
      gapSize: 0.045,
      transparent: true,
      opacity: 0.72,
    });
    const line = new THREE.Line(geom, mat);
    line.computeLineDistances();
    return line;
  }, [ghostTrail]);

  useEffect(() => {
    return () => {
      if (trailLineObj) {
        trailLineObj.geometry.dispose();
        (trailLineObj.material as THREE.Material).dispose();
      }
    };
  }, [trailLineObj]);

  useEffect(() => {
    return () => {
      if (ghostLineObj) {
        ghostLineObj.geometry.dispose();
        (ghostLineObj.material as THREE.Material).dispose();
      }
    };
  }, [ghostLineObj]);

  return (
    <group>
      {/* Heavy Machined Base Pedestal */}
      <group position={BASE_POS}>
        <mesh position={[0, 0.03, 0]} castShadow receiveShadow>
          <cylinderGeometry args={[0.24, 0.27, 0.06, 32]} />
          <meshStandardMaterial color="#232528" metalness={0.65} roughness={0.35} />
        </mesh>
        <group ref={turretRef}>
          <mesh position={[0, 0.16, 0]} castShadow receiveShadow>
            <cylinderGeometry args={[0.15, 0.17, 0.2, 28]} />
            <meshStandardMaterial color="#D8D5CD" metalness={0.35} roughness={0.35} />
          </mesh>
          <mesh position={[0, SHOULDER_H, 0]} rotation={[0, 0, Math.PI / 2]} castShadow>
            <cylinderGeometry args={[0.095, 0.095, 0.21, 24]} />
            <meshStandardMaterial color="#25282C" metalness={0.6} roughness={0.35} />
          </mesh>
          <mesh position={[0, 0.265, 0]}>
            <cylinderGeometry args={[0.154, 0.154, 0.018, 28]} />
            <meshStandardMaterial color="#C84B24" roughness={0.4} metalness={0.15} />
          </mesh>
        </group>
      </group>

      {/* Upper Arm Link (unit-height cylinder scaled dynamically in useFrame) */}
      <group ref={upperBeamRef}>
        <mesh castShadow receiveShadow>
          <cylinderGeometry args={[0.049, 0.056, 1, 18]} />
          <meshStandardMaterial color="#E5E2DA" metalness={0.35} roughness={0.34} />
        </mesh>
        <mesh>
          <boxGeometry args={[0.036, 0.78, 0.116]} />
          <meshStandardMaterial color="#2C2F33" metalness={0.5} roughness={0.42} />
        </mesh>
      </group>

      {/* Elbow Actuator Drum */}
      <mesh ref={elbowRef} castShadow>
        <sphereGeometry args={[0.082, 24, 24]} />
        <meshStandardMaterial color="#26282C" metalness={0.55} roughness={0.35} />
      </mesh>

      {/* Forearm Link */}
      <group ref={foreBeamRef}>
        <mesh castShadow receiveShadow>
          <cylinderGeometry args={[0.04, 0.045, 1, 18]} />
          <meshStandardMaterial color="#ECE9E1" metalness={0.35} roughness={0.34} />
        </mesh>
        <mesh>
          <boxGeometry args={[0.029, 0.78, 0.094]} />
          <meshStandardMaterial color="#2C2F33" metalness={0.5} roughness={0.42} />
        </mesh>
      </group>

      {/* Vertical Wrist Assembly & Parallel Gripper */}
      <group ref={wristGroupRef}>
        <mesh castShadow>
          <cylinderGeometry args={[0.062, 0.058, 0.11, 24]} />
          <meshStandardMaterial color="#25282C" metalness={0.6} roughness={0.32} />
        </mesh>
        <mesh position={[0, -0.04, 0]}>
          <cylinderGeometry args={[0.065, 0.065, 0.016, 24]} />
          <meshStandardMaterial color={holding ? "#1A6B5C" : "#C84B24"} roughness={0.35} />
        </mesh>
        <mesh position={[0, -0.075, 0.045]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.024, 0.024, 0.022, 18]} />
          <meshStandardMaterial color="#141618" metalness={0.8} roughness={0.2} />
        </mesh>
        {/* Crossbar scaled cleanly in X via useFrame */}
        <mesh ref={crossbarRef} position={[0, -0.1, 0]} castShadow>
          <boxGeometry args={[1, 0.036, 0.062]} />
          <meshStandardMaterial color="#303338" metalness={0.55} roughness={0.38} />
        </mesh>
        {/* Left Jaw (reaches down to y = -0.295 relative to wristPivot, contacting bowl rim at 0.13m) */}
        <group ref={leftJawRef} position={[-0.18, -0.205, 0]}>
          <mesh castShadow>
            <boxGeometry args={[0.024, 0.18, 0.046]} />
            <meshStandardMaterial color="#D8D5CE" metalness={0.4} roughness={0.32} />
          </mesh>
          <mesh position={[0.013, -0.02, 0]}>
            <boxGeometry args={[0.008, 0.125, 0.042]} />
            <meshStandardMaterial color={holding ? "#1A6B5C" : "#1C1E21"} roughness={0.85} />
          </mesh>
        </group>
        {/* Right Jaw */}
        <group ref={rightJawRef} position={[0.18, -0.205, 0]}>
          <mesh castShadow>
            <boxGeometry args={[0.024, 0.18, 0.046]} />
            <meshStandardMaterial color="#D8D5CE" metalness={0.4} roughness={0.32} />
          </mesh>
          <mesh position={[-0.013, -0.02, 0]}>
            <boxGeometry args={[0.008, 0.125, 0.042]} />
            <meshStandardMaterial color={holding ? "#1A6B5C" : "#1C1E21"} roughness={0.85} />
          </mesh>
        </group>
      </group>

      {ghostLineObj && <primitive object={ghostLineObj} />}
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
  contrastGamma,
}: {
  grid: number[][];
  attendedXY: [number, number];
  matchConf: number;
  isHold: boolean;
  tintColor: string;
  contrastGamma: boolean;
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
          const lin = val / maxVal;
          const norm = contrastGamma ? Math.pow(lin, 1.45) : lin;
          if (norm < 0.06) return null;
          // Exact normToWorldXZ alignment (fixes the +0.044m Z offset!)
          const [x, z] = normToWorldXZ((c + 0.5) / 8, (r + 0.5) / 8);
          return (
            <mesh key={`${r}-${c}`} position={[x, 0, z]} rotation={[-Math.PI / 2, 0, 0]}>
              <planeGeometry args={[cellW * 0.92, cellD * 0.92]} />
              <meshBasicMaterial
                color={tintColor}
                transparent
                opacity={norm * 0.48}
                depthWrite={false}
              />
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
  const desiredPosRef = useRef(new THREE.Vector3());
  const desiredLookRef = useRef(new THREE.Vector3());

  useFrame((_, delta) => {
    const cam = camera as THREE.PerspectiveCamera;
    if (mode === "wrist") {
      const w = wristTargetRef.current;
      desiredPosRef.current.set(w.x, Math.max(0.26, w.y + 0.06), w.z + 0.03);
      desiredLookRef.current.set(w.x, 0.0, w.z - 0.01);
      cam.position.lerp(desiredPosRef.current, Math.min(1, delta * 12));
      lookAtVec.current.lerp(desiredLookRef.current, Math.min(1, delta * 12));
      cam.lookAt(lookAtVec.current);
      if (Math.abs(cam.fov - 62) > 0.2) {
        cam.fov = THREE.MathUtils.damp(cam.fov, 62, 8, delta);
        cam.updateProjectionMatrix();
      }
    } else if (mode === "overhead") {
      desiredPosRef.current.set(0, 3.35, 0.12);
      desiredLookRef.current.set(0, 0, 0.02);
      cam.position.lerp(desiredPosRef.current, Math.min(1, delta * 8));
      lookAtVec.current.lerp(desiredLookRef.current, Math.min(1, delta * 8));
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
  ghostTrail3D?: Array<[number, number, number]>;
  attentionSource: AttentionSource;
  onAttentionSourceChange: (src: AttentionSource) => void;
  onRepositionObjects: (next: SceneObject[]) => void;
  ghostLabel?: string;
};

export default function RobotStudio3D({
  baseObjects,
  step,
  armTrail3D,
  ghostTrail3D = [],
  attentionSource,
  onAttentionSourceChange,
  onRepositionObjects,
  ghostLabel = "Dashed teal = natural baseline · Solid vermilion = intervened",
}: Props) {
  const [cameraMode, setCameraMode] = useState<CameraMode>("studio");
  const [showAttn, setShowAttn] = useState(true);
  const [showModelEye, setShowModelEye] = useState(true);
  const [contrastGamma, setContrastGamma] = useState(false);
  const [selectedObjId, setSelectedObjId] = useState<string | null>(null);
  const wristTargetRef = useRef(new THREE.Vector3(0, 1.04, 0.7));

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
  const frameDelta = step?.frame_pixel_delta ?? 0;
  const isFrameStatic = (step?.step ?? 0) > 0 && frameDelta < 0.001;

  return (
    <div className="pane-inner">
      <div className="pane-header">
        <div className="pane-title-block">
          <span className="pane-index">01</span>
          <h2>
            3D Replay &amp; Model-Eye Perception
          </h2>
        </div>

        <div className="seg-group" role="group" aria-label="3D replay camera perspective">
          {(
            [
              ["studio", "3D Replay"],
              ["overhead", "Top-Down Replay"],
              ["wrist", "Gripper Replay"],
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

      {/* Interactive 3D WebGL Replay Viewport + Truthful Model-Eye Inset */}
      <div className="studio-viewport">
        <Canvas
          shadows
          dpr={[1, 2]}
          camera={{ position: [1.92, 1.98, 2.38], fov: 42, near: 0.01, far: 30 }}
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
            <mesh position={[0, -0.085, 0]}>
              <boxGeometry args={[DESK_W + 0.1, 0.03, DESK_D + 0.1]} />
              <meshStandardMaterial color="#2D2F33" roughness={0.6} metalness={0.35} />
            </mesh>
            {/* Rectangular 8x8 reference grid aligned identically to normToWorldXZ */}
            <gridHelper
              args={[DESK_W, 8, "#B8AE9D", "#CBC2B2"]}
              position={[0, 0.002, -0.02 * DESK_D]}
              scale={[1, 1, DESK_D / DESK_W]}
            />
          </group>

          {showAttn && step && activeGrid && (
            <AttentionOverlay3D
              grid={activeGrid}
              attendedXY={step.attended_xy}
              matchConf={step.match_confidence}
              isHold={step.phase === "HOLD"}
              tintColor={attnTint}
              contrastGamma={contrastGamma}
            />
          )}

          {displayObjects.map((obj) => (
            <DeskObject3D
              key={obj.id}
              obj={obj}
              selected={selectedObjId === obj.id}
              onSelect={(id) => setSelectedObjId((prev) => (prev === id ? null : id))}
            />
          ))}

          <ArticulatedArm3D
            step={step}
            trail={armTrail3D}
            ghostTrail={ghostTrail3D}
            wristTargetRef={wristTargetRef}
          />

          <CameraRig mode={cameraMode} wristTargetRef={wristTargetRef} />
        </Canvas>

        {/* Minimal Scientific Telemetry Overlay with Explicit Replay Provenance */}
        <div className="viewport-hud-top">
          <span
            className="hud-tag"
            title="This 3D WebGL scene replays arm IK and desk physics; SeqVLA actually sees the 32×32 2D Model-Eye tensor shown in the inset."
          >
            <Camera size={11} />
            {cameraMode === "wrist"
              ? "GRIPPER REPLAY · NOT MODEL INPUT"
              : cameraMode === "overhead"
                ? "TOP-DOWN REPLAY · NOT MODEL INPUT"
                : "3D REPLAY (NOT MODEL INPUT)"}
          </span>
          {step && (
            <span className="hud-tag mono">
              MATCH {confPct}% · Z {step.arm.z.toFixed(2)} · ΔXY {distToTarget.toFixed(2)}
            </span>
          )}
        </div>

        {/* Truthful Model-Eye 32×32 PiP Inset */}
        {showModelEye && step?.input_frame_rgb_b64 && (
          <div
            className="model-eye-pip"
            title="Exact 3×32×32 RGB tensor rendered by scene.py and passed into SeqVLA.vision_conv1 at this step (2D tabletop only; arm state enters via 5D proprioception)."
          >
            <div className="model-eye-head">
              <span className="mono">MODEL INPUT · 32×32</span>
              <span className={`delta-chip ${isFrameStatic ? "static" : "shifted"}`}>
                {step.step === 0
                  ? "t=1 INIT"
                  : isFrameStatic
                    ? "Δ 0% STATIC"
                    : `Δ ${(frameDelta * 100).toFixed(0)}%`}
              </span>
            </div>
            <ModelEyeCanvas b64={step.input_frame_rgb_b64} size={88} />
            <div className="model-eye-foot">
              {isFrameStatic
                ? "No arm pixels · proprioception-driven"
                : "2D top-down sprite · no arm pixels"}
            </div>
          </div>
        )}

        <div className="viewport-hud-bottom">
          <div className="hud-btn-group">
            <button type="button" className="hud-btn" onClick={() => setShowAttn((s) => !s)}>
              {showAttn ? <Eye size={12} /> : <EyeOff size={12} />}
              {showAttn ? "Attn On" : "Attn Off"}
            </button>
            {showAttn && (
              <button
                type="button"
                className="hud-btn"
                onClick={() => setContrastGamma((g) => !g)}
                title="Toggle between linear softmax probability opacity and γ=1.45 contrast boost"
              >
                {contrastGamma ? "γ=1.45" : "Linear"}
              </button>
            )}
            <button
              type="button"
              className={`hud-btn ${showModelEye ? "active" : ""}`}
              onClick={() => setShowModelEye((m) => !m)}
              title="Toggle the exact 32×32 RGB tensor fed into SeqVLA"
            >
              <ScanEye size={12} /> 32×32 Input
            </button>
          </div>

          {ghostTrail3D.length > 1 ? (
            <span className="hud-hint ghost-key">{ghostLabel}</span>
          ) : selectedObjId ? (
            <span className="hud-hint active">
              <Move size={11} /> Click anywhere on the desk to move object
            </span>
          ) : (
            <span className="hud-hint">
              Click object to move · <GlossaryTerm id="inverse_kinematics">3-DOF IK</GlossaryTerm>
            </span>
          )}
        </div>
      </div>

      {/* Per-Word & Per-Head Causal Spatial Attention Bar */}
      {step && (
        <div className="subtoolbar">
          <span className="sub-label">
            <Crosshair size={11} />{" "}
            <GlossaryTerm id="cross_attention">Cross-Attention</GlossaryTerm>
          </span>
          <div className="token-tabs">
            <button
              type="button"
              className={attentionSource.kind === "combined" ? "active" : ""}
              onClick={() => onAttentionSourceChange({ kind: "combined" })}
              title="Product-of-Experts intersection of all per-word spatial attention maps"
            >
              Combined (PoE)
            </button>
            <button
              type="button"
              className={
                attentionSource.kind === "head" && attentionSource.index === 0 ? "active" : ""
              }
              onClick={() => onAttentionSourceChange({ kind: "head", index: 0 })}
              title="Head 1 specializes in color-matching patches across the desk"
            >
              H1 · Color
            </button>
            <button
              type="button"
              className={
                attentionSource.kind === "head" && attentionSource.index === 1 ? "active" : ""
              }
              onClick={() => onAttentionSourceChange({ kind: "head", index: 1 })}
              title="Head 2 specializes in shape-matching patches across the desk"
            >
              H2 · Shape
            </button>
            {step.tokens.slice(0, 4).map((tok, i) => (
              <button
                type="button"
                key={`${tok.word}-${i}`}
                className={
                  attentionSource.kind === "token" && attentionSource.index === i
                    ? "active word"
                    : "word"
                }
                onClick={() => onAttentionSourceChange({ kind: "token", index: i })}
                title={`Causal per-word spatial map (weight ${Math.round(tok.weight * 100)}%) — intersects into Combined (PoE)`}
              >
                “{tok.word}” <em>{Math.round(tok.weight * 100)}%</em>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Predicate-Accurate Narrative Caption for Current Step */}
      <p className="editorial-caption">
        {step?.explanation ?? "Running closed-loop Vision-Language-Action rollout…"}
      </p>
    </div>
  );
}
