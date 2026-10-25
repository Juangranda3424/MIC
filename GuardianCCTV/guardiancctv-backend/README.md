# Instalar las dependencias de desarrollo

pip install -r requirements.txt

# Para ejecutar el servidor de desarrollo, usa el siguiente comando:

uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Para craer el usuario administrador inicial, ejecuta el siguiente comando en el gestor de base de datos (por ejemplo, pgAdmin o psql):

```bash

INSERT INTO public.users (role_id,name,last_name,email,hashed_password,is_active,created_at) VALUES
	 (1,'Administrador','Administrador','administradpr@guardiancctv.com','$2b$12$41CaGt4GiW8EHL54VGfZrOr6xkxHqk3XWO6CWhkx3XBdvvJNPtHYm',true,'2026-10-16 19:21:51.999922-05');
```

Es el equivalente en Json: 

```bash
{
  "name": "Administrador",
  "last_name": "Administrador",
  "email": "administradpr@guardiancctv.com",
  "password": "Vikingofarifor123.",
  "role_id": 1,
  "is_active": true
}
```