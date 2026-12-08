import type { NextConfig } from "next";
import path from "path";
import fs from "fs";
import { fileURLToPath } from "url";
import { config as loadEnv } from "dotenv";

const projectDir = path.dirname(fileURLToPath(import.meta.url));

// Single source of truth: `CrowdSense-AI/.env`
const envLocations = [
  path.join(projectDir, "..", ".env"),
  path.join(projectDir, ".env"),
  path.join(process.cwd(), ".env"),
  path.join(process.cwd(), "..", ".env"),
];
for (const envPath of envLocations) {
  if (fs.existsSync(envPath)) {
    loadEnv({ path: envPath, override: false });
  }
}

// Bridge backend names → Next public client (only if not already set locally).
if (process.env.SUPABASE_URL && !process.env.NEXT_PUBLIC_SUPABASE_URL) {
  process.env.NEXT_PUBLIC_SUPABASE_URL = process.env.SUPABASE_URL;
}
if (process.env.SUPABASE_ANON_KEY && !process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY) {
  process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = process.env.SUPABASE_ANON_KEY;
}
if (process.env.GOOGLE_MAPS_API_KEY && !process.env.NEXT_PUBLIC_GOOGLE_MAPS_API_KEY) {
  process.env.NEXT_PUBLIC_GOOGLE_MAPS_API_KEY = process.env.GOOGLE_MAPS_API_KEY;
}

const nextConfig: NextConfig = {
  /* config options here */
};

// @ts-ignore turbopack root
nextConfig.turbopack = {
  root: projectDir,
};

export default nextConfig;
