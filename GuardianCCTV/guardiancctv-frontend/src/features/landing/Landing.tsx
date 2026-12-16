import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { DetectionCore } from "./DetectionCore";

/**
 * Landing pública de GuardianCCTV.
 * Todas las afirmaciones salen del código real: detección YOLO de armas +
 * pose para saber si el arma está empuñada, alertas en vivo por WebSocket,
 * control de acceso por roles y retención de fotogramas.
 */

const NAV_LINKS = [
  { href: "#capacidades", label: "Capacidades" },
  { href: "#arquitectura", label: "Arquitectura" },
];

const fadeUp = {
  hidden: { opacity: 0, y: 24 },
  visible: { opacity: 1, y: 0 },
};

function Navbar() {
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <motion.header
      initial={{ y: -64, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.6, ease: "easeOut" }}
      className={`fixed inset-x-0 top-0 z-50 transition-all duration-300 ${
        scrolled
          ? "bg-[#050505]/85 backdrop-blur-md border-b border-white/10"
          : "bg-transparent border-b border-transparent"
      }`}
    >
      <nav className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
        <a href="#" className="flex items-center gap-2.5">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/15 bg-[#0F0F12]">
            <svg viewBox="0 0 24 24" className="h-4 w-4 text-sky-300" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 2l7 4v6c0 5-3.5 8.5-7 10-3.5-1.5-7-5-7-10V6l7-4z" />
            </svg>
          </span>
          <span className="text-sm font-semibold tracking-[0.18em] text-white uppercase">
            Guardian<span className="text-sky-300">CCTV</span>
          </span>
        </a>

        <div className="hidden items-center gap-8 md:flex">
          {NAV_LINKS.map((l) => (
            <a
              key={l.href}
              href={l.href}
              className="text-sm text-white/60 transition-colors hover:text-white"
            >
              {l.label}
            </a>
          ))}
        </div>

        <Link
          to="/dashboard"
          className="rounded-lg border border-white/15 bg-[#0F0F12] px-4 py-2 text-sm font-medium text-white transition-all hover:border-sky-300/50 hover:bg-white/5"
        >
          Entrar a la app
        </Link>
      </nav>
    </motion.header>
  );
}

function Hero() {
  return (
    <section className="relative flex min-h-screen items-center overflow-hidden">
      {/* Escena 3D de fondo */}
      <div className="absolute inset-0 z-0">
        <DetectionCore />
      </div>
      {/* Velos para legibilidad */}
      <div className="pointer-events-none absolute inset-0 z-10 bg-[radial-gradient(ellipse_at_center,transparent_0%,#050505_78%)]" />

      <div className="relative z-20 mx-auto max-w-6xl px-6 pt-24">
        <motion.div
          initial="hidden"
          animate="visible"
          transition={{ staggerChildren: 0.14 }}
          className="max-w-2xl"
        >
          <motion.p
            variants={fadeUp}
            className="mb-5 inline-flex items-center gap-2 rounded-full border border-white/10 bg-[#0F0F12]/80 px-4 py-1.5 text-xs tracking-[0.2em] text-sky-300 uppercase"
          >
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-sky-300" />
            Detección de armas en tiempo real
          </motion.p>

          <motion.h1
            variants={fadeUp}
            className="text-5xl leading-[1.1] font-bold tracking-tight text-white md:text-7xl"
          >
            Vigilancia que
            <br />
            <span className="bg-gradient-to-r from-white via-sky-200 to-white/70 bg-clip-text text-transparent">
              ve el peligro
            </span>
            <br />
            antes que tú.
          </motion.h1>

          <motion.p
            variants={fadeUp}
            className="mt-6 max-w-xl text-base leading-[1.6] text-white/60 md:text-lg"
          >
            GuardianCCTV analiza cada stream de tus cámaras con redes
            neuronales YOLO: detecta armas de fuego y cuchillos, evalúa con un
            modelo de pose si el arma está siendo empuñada y envía alertas
            críticas al instante a tu equipo de seguridad.
          </motion.p>

          <motion.div variants={fadeUp} className="mt-10 flex flex-wrap items-center gap-4">
            <Link
              to="/dashboard"
              className="group inline-flex items-center gap-2 rounded-lg bg-white px-6 py-3 text-sm font-semibold text-[#050505] transition-all hover:bg-sky-200"
            >
              Ver dashboard
              <svg className="h-4 w-4 transition-transform group-hover:translate-x-0.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M5 12h14M12 5l7 7-7 7" />
              </svg>
            </Link>
            <a
              href="#capacidades"
              className="rounded-lg border border-white/15 px-6 py-3 text-sm font-medium text-white/80 transition-colors hover:border-white/40 hover:text-white"
            >
              Explorar capacidades
            </a>
          </motion.div>
        </motion.div>
      </div>

      <div className="absolute bottom-8 left-1/2 z-20 -translate-x-1/2">
        <motion.div
          animate={{ y: [0, 8, 0] }}
          transition={{ repeat: Infinity, duration: 2, ease: "easeInOut" }}
          className="flex h-9 w-5 items-start justify-center rounded-full border border-white/20 p-1.5"
        >
          <div className="h-2 w-1 rounded-full bg-white/50" />
        </motion.div>
      </div>
    </section>
  );
}

const CAPABILITIES = [
  {
    title: "Detección de armas con IA",
    body: "Un modelo YOLO entrenado con datasets propios identifica armas de fuego y cuchillos en cada fotograma, con umbrales de confianza configurables.",
    tag: "YOLO + PyTorch",
  },
  {
    title: "Pose: ¿el arma está empuñada?",
    body: "Si aparece un arma, un modelo de pose estima las muñecas y hombros de la persona para elevar la confianza solo cuando el arma está en la mano. Menos falsas alarmas.",
    tag: "YOLOv8n-Pose",
  },
  {
    title: "Alertas en vivo por WebSocket",
    body: "Al sostener riesgo alto durante varios frames seguidos, la alerta llega al instante a todos los operadores conectados, con fotogramas anotados como evidencia.",
    tag: "Tiempo real",
  },
  {
    title: "Acceso y auditoría por roles",
    body: "Administradores, supervisores y guardias con permisos distintos. Cada alerta se revisa (confirmada o falsa alarma), con autoría registrada.",
    tag: "JWT + RBAC",
  },
];

function Capabilities() {
  return (
    <section id="capacidades" className="relative py-28">
      <div className="mx-auto max-w-6xl px-6">
        <motion.div
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, margin: "-80px" }}
          transition={{ staggerChildren: 0.1 }}
        >
          <motion.p variants={fadeUp} className="mb-3 text-xs tracking-[0.24em] text-sky-300 uppercase">
            Capacidades
          </motion.p>
          <motion.h2 variants={fadeUp} className="max-w-xl text-3xl font-bold tracking-tight text-white md:text-4xl">
            Cada módulo existe por una razón.
          </motion.h2>

          <div className="mt-12 grid gap-4 md:grid-cols-2">
            {CAPABILITIES.map((c, i) => (
              <motion.article
                key={c.title}
                variants={fadeUp}
                className={`group rounded-2xl border border-white/10 bg-[#0F0F12] p-7 transition-colors hover:border-white/25 ${
                  i === 0 ? "md:col-span-2" : ""
                }`}
              >
                <div className="flex items-start justify-between gap-4">
                  <h3 className="text-lg font-semibold text-white">{c.title}</h3>
                  <span className="shrink-0 rounded-full border border-white/10 px-3 py-1 text-[11px] tracking-wide text-white/50">
                    {c.tag}
                  </span>
                </div>
                <p className="mt-3 text-sm leading-[1.65] text-white/55">{c.body}</p>
              </motion.article>
            ))}
          </div>
        </motion.div>
      </div>
    </section>
  );
}

const PIPELINE = [
  {
    step: "01",
    title: "Captura del stream",
    body: "El backend FastAPI recibe el video de cada cámara conectada por WebSocket; la detección corre solo mientras alguien vigila esa cámara.",
  },
  {
    step: "02",
    title: "Detección de armas",
    body: "Un detector YOLO analiza cada fotograma en GPU o CPU y localiza armas de fuego y cuchillos con su confianza.",
  },
  {
    step: "03",
    title: "Análisis de pose",
    body: "Si hay un arma, un modelo de pose (YOLOv8n-Pose) localiza muñecas y hombros para decidir si el arma está empuñada y ajustar el nivel de riesgo.",
  },
  {
    step: "04",
    title: "Alerta y revisión",
    body: "Riesgo alto sostenido dispara una alerta: se difunde en vivo, guarda fotogramas anotados y queda en el historial para confirmar o marcar falsa alarma.",
  },
];

function Architecture() {
  return (
    <section id="arquitectura" className="relative py-28">
      <div className="mx-auto max-w-6xl px-6">
        <motion.div
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, margin: "-80px" }}
          transition={{ staggerChildren: 0.1 }}
        >
          <motion.p variants={fadeUp} className="mb-3 text-xs tracking-[0.24em] text-sky-300 uppercase">
            Arquitectura
          </motion.p>
          <motion.h2 variants={fadeUp} className="max-w-xl text-3xl font-bold tracking-tight text-white md:text-4xl">
            Del fotograma a la alerta, en cuatro pasos.
          </motion.h2>

          <div className="mt-14 grid gap-6 md:grid-cols-4">
            {PIPELINE.map((p, i) => (
              <motion.div key={p.step} variants={fadeUp} className="relative">
                {i < PIPELINE.length - 1 && (
                  <div className="absolute top-5 left-[calc(100%-1.5rem)] hidden h-px w-12 bg-gradient-to-r from-white/25 to-transparent md:block" />
                )}
                <span className="text-sm font-semibold tracking-widest text-sky-300">
                  {p.step}
                </span>
                <h3 className="mt-3 text-base font-semibold text-white">{p.title}</h3>
                <p className="mt-2 text-sm leading-[1.65] text-white/55">{p.body}</p>
              </motion.div>
            ))}
          </div>
        </motion.div>
      </div>
    </section>
  );
}

function Footer() {
  return (
    <footer className="border-t border-white/10 py-10">
      <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-4 px-6 sm:flex-row">
        <p className="text-sm text-white/40">
          GuardianCCTV — visión artificial para seguridad física.
        </p>
        <div className="flex items-center gap-6">
          <a
            href="https://github.com/Juangranda3424/MIC"
            target="_blank"
            rel="noreferrer"
            className="text-sm text-white/55 transition-colors hover:text-white"
          >
            GitHub · Juangranda3424/MIC
          </a>
          <span className="text-sm text-white/30">© 2026</span>
        </div>
      </div>
    </footer>
  );
}

export default function Landing() {
  useEffect(() => {
    window.scrollTo(0, 0);
  }, []);

  return (
    <main className="min-h-screen bg-[#050505] text-white antialiased">
      <Navbar />
      <Hero />
      <Capabilities />
      <Architecture />
      <Footer />
    </main>
  );
}
