type DevUser = {
  id: string;
  name: string;
  email: string;
  password?: string;
  role?: string;
  created_at: string;
};

// Global in-memory cache for dev mode across hot-reloads
declare global {
  // eslint-disable-next-line no-var
  var __DEV_USERS__: DevUser[] | undefined;
}

if (!global.__DEV_USERS__) {
  global.__DEV_USERS__ = [
    {
      id: "usr_demo_1",
      name: "Demo Commuter",
      email: "demo@forevia.ai",
      password: "password123",
      role: "commuter",
      created_at: new Date().toISOString(),
    },
  ];
}

export function isSupabaseAuthConfigured(): boolean {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL || process.env.SUPABASE_URL;
  const key =
    process.env.SUPABASE_SERVICE_ROLE_KEY ||
    process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY ||
    process.env.SUPABASE_KEY;

  if (!url || !key) return false;
  if (
    url.includes("placeholder-forevia") ||
    url.includes("dummy.supabase.co") ||
    url.includes("your_supabase") ||
    key.includes("your_supabase")
  ) {
    return false;
  }

  try {
    const parsed = new URL(url);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

export function devSignup(
  fullName: string,
  email: string,
  password?: string
): { user: DevUser } | { error: string } {
  const users = global.__DEV_USERS__ || [];
  const normalizedEmail = email.trim().toLowerCase();

  const existing = users.find((u) => u.email.toLowerCase() === normalizedEmail);
  if (existing) {
    return { error: "An account with this email already exists" };
  }

  const newUser: DevUser = {
    id: `usr_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    name: fullName.trim(),
    email: normalizedEmail,
    password: password || "",
    role: "commuter",
    created_at: new Date().toISOString(),
  };

  users.push(newUser);
  global.__DEV_USERS__ = users;

  const { password: _, ...userSafe } = newUser;
  return { user: userSafe as DevUser };
}

export function devLogin(
  email: string,
  password?: string
): { user: DevUser } | { error: string } {
  const users = global.__DEV_USERS__ || [];
  const normalizedEmail = email.trim().toLowerCase();

  const existing = users.find((u) => u.email.toLowerCase() === normalizedEmail);
  if (!existing) {
    // For convenience in demo / dev, create account automatically if not found
    return devSignup(email.split("@")[0] || "User", email, password);
  }

  if (password && existing.password && existing.password !== password) {
    return { error: "Invalid email or password" };
  }

  const { password: _, ...userSafe } = existing;
  return { user: userSafe as DevUser };
}
