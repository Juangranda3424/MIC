-- Creación de la tabla Roles
CREATE TABLE Roles (
    id_rol SERIAL PRIMARY KEY,
    nombre VARCHAR(50) NOT NULL,
    descripcion VARCHAR(255)
);

-- Creación de la tabla Usuarios
CREATE TABLE Usuarios (
    id_usuario SERIAL PRIMARY KEY,
    id_rol INT NOT NULL,
    nombre VARCHAR(50) NOT NULL,
    apellido VARCHAR(50) NOT NULL,
    email VARCHAR(100) UNIQUE NOT NULL,
    contrasena_hash VARCHAR(255) NOT NULL,
    activo BOOLEAN DEFAULT TRUE,
    fecha_creacion TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_usuario_rol FOREIGN KEY (id_rol) REFERENCES Roles(id_rol)
);

-- Creación de la tabla Camaras
CREATE TABLE Camaras (
    id_camara SERIAL PRIMARY KEY,
    nombre_camara VARCHAR(100) NOT NULL,
    ubicacion VARCHAR(150) NOT NULL,
    url_stream VARCHAR(255) NOT NULL,
    estado VARCHAR(50) DEFAULT 'activo',
    fecha_registro TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    id_usuario INT NOT NULL,
    CONSTRAINT fk_camara_usuario FOREIGN KEY (id_usuario) REFERENCES Usuarios(id_usuario)
);

-- Creación de la tabla Alertas
CREATE TABLE Alertas (
    id_alerta SERIAL PRIMARY KEY,
    id_camara INT NOT NULL,
    fecha_hora TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    nivel_critico VARCHAR(50) NOT NULL,
    estado_alerta VARCHAR(50) DEFAULT 'pendiente',
    id_usuario_revisor INT,
    CONSTRAINT fk_alerta_camara FOREIGN KEY (id_camara) REFERENCES Camaras(id_camara),
    CONSTRAINT fk_alerta_usuario_revisor FOREIGN KEY (id_usuario_revisor) REFERENCES Usuarios(id_usuario)
);

-- Creación de la tabla Historial_Acciones
CREATE TABLE Historial_Acciones (
    id_log SERIAL PRIMARY KEY,
    id_usuario INT NOT NULL,
    accion VARCHAR(255) NOT NULL,
    fecha_registro TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_historial_usuario FOREIGN KEY (id_usuario) REFERENCES Usuarios(id_usuario)
);