import { createClient, SupabaseClient } from "@supabase/supabase-js";

function getValidSupabaseConfig() {
  const rawUrl = process.env.NEXT_PUBLIC_SUPABASE_URL || process.env.SUPABASE_URL;
  const rawKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY || process.env.SUPABASE_KEY || process.env.SUPABASE_ANON_KEY;

  let isValid = false;
  if (rawUrl && typeof rawUrl === "string") {
    try {
      const u = new URL(rawUrl);
      if (
        (u.protocol === "http:" || u.protocol === "https:") &&
        !rawUrl.includes("your_supabase_url_here")
      ) {
        isValid = true;
      }
    } catch {
      isValid = false;
    }
  }

  const url = isValid && rawUrl ? rawUrl : "https://placeholder-forevia.supabase.co";
  const key = isValid && rawKey && !rawKey.includes("your_supabase") ? rawKey : "placeholder-anon-key";
  return { url, key };
}

const { url, key } = getValidSupabaseConfig();
export const supabase: SupabaseClient = createClient(url, key);
