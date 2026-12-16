import { useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Float } from "@react-three/drei";
import * as THREE from "three";

/**
 * Núcleo geométrico de detección: representa el motor de visión (YOLO + pose)
 * como un icosaedro wireframe que contiene un sólido más denso. Rota solo,
 * sigue al cursor y reacciona al scroll.
 */

function CoreMesh() {
  const outer = useRef<THREE.Mesh>(null);
  const inner = useRef<THREE.Mesh>(null);
  const ring = useRef<THREE.Mesh>(null);

  useFrame(({ pointer, clock }) => {
    const t = clock.getElapsedTime();
    const scroll =
      typeof window !== "undefined"
        ? window.scrollY / Math.max(window.innerHeight, 1)
        : 0;

    for (const ref of [outer, inner, ring]) {
      const m = ref.current;
      if (!m) continue;
      // Seguimiento suave del cursor
      m.rotation.y += (pointer.x * 0.6 - m.rotation.y) * 0.03;
      m.rotation.x += (-pointer.y * 0.4 - m.rotation.x) * 0.03;
      // Rotación continua + empuje extra con el scroll
      m.rotation.z += 0.0025 + scroll * 0.01;
      m.rotation.y += 0.004 + scroll * 0.008;
    }
    if (outer.current) {
      outer.current.position.y = Math.sin(t * 0.6) * 0.08 - scroll * 0.6;
    }
  });

  return (
    <group>
      {/* Núcleo sólido interior */}
      <mesh ref={inner}>
        <icosahedronGeometry args={[1, 1]} />
        <meshStandardMaterial
          color="#c8cdd6"
          metalness={0.9}
          roughness={0.25}
          flatShading
        />
      </mesh>

      {/* Malla wireframe exterior: la "retina" del detector */}
      <mesh ref={outer} scale={1.55}>
        <icosahedronGeometry args={[1, 2]} />
        <meshBasicMaterial color="#7dd3fc" wireframe transparent opacity={0.22} />
      </mesh>

      {/* Anillo orbital: barrido de escaneo */}
      <mesh ref={ring} rotation={[Math.PI / 2.2, 0, 0]}>
        <torusGeometry args={[2.3, 0.012, 16, 128]} />
        <meshBasicMaterial color="#e2e8f0" transparent opacity={0.5} />
      </mesh>
      <mesh rotation={[Math.PI / 1.7, 0.4, 0]}>
        <torusGeometry args={[2.7, 0.008, 16, 128]} />
        <meshBasicMaterial color="#7dd3fc" transparent opacity={0.28} />
      </mesh>

      {/* Nodos de detección: puntos flotando alrededor */}
      {[
        [2.1, 0.9, -0.6],
        [-1.9, -1.1, 0.8],
        [0.6, -2.2, 1.1],
        [-1.2, 1.8, -1.0],
      ].map((pos, i) => (
        <mesh key={i} position={pos as [number, number, number]}>
          <sphereGeometry args={[0.045, 16, 16]} />
          <meshBasicMaterial color="#7dd3fc" />
        </mesh>
      ))}
    </group>
  );
}

export function DetectionCore() {
  return (
    <Canvas
      camera={{ position: [0, 0, 6.5], fov: 42 }}
      dpr={[1, 2]}
      gl={{ antialias: true, alpha: true }}
      style={{ background: "transparent" }}
    >
      <ambientLight intensity={0.5} />
      <directionalLight position={[4, 5, 6]} intensity={1.4} color="#ffffff" />
      <directionalLight position={[-5, -3, -4]} intensity={0.5} color="#7dd3fc" />
      <Float speed={1.2} rotationIntensity={0.25} floatIntensity={0.5}>
        <CoreMesh />
      </Float>
    </Canvas>
  );
}
