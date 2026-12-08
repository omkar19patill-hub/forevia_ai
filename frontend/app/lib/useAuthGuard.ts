"use client";

import { useState, useEffect, useCallback } from "react";
import { useRouter } from "next/navigation";

export interface AuthUser {
  id?: string;
  name?: string;
  fullName?: string;
  email?: string;
  [key: string]: any;
}

export function useAuthGuard() {
  const router = useRouter();
  const [user, setUser] = useState<AuthUser | null>(null);
  const [userName, setUserName] = useState<string>("Commuter");
  const [isLoading, setIsLoading] = useState<boolean>(true);

  useEffect(() => {
    if (typeof window === "undefined") return;

    try {
      const stored = localStorage.getItem("user");
      if (stored) {
        const parsed: AuthUser = JSON.parse(stored);
        setUser(parsed);
        const name = parsed.name || parsed.fullName || (parsed.email ? parsed.email.split("@")[0] : "Commuter");
        setUserName(name);
        setIsLoading(false);
        return;
      }
    } catch (e) {
      console.warn("Failed to parse user from localStorage", e);
    }

    // Default demo user if no user is saved, allowing smooth demo testing
    const demoUser: AuthUser = {
      id: "usr_demo",
      name: "Demo Commuter",
      email: "demo@forevia.ai",
    };
    try {
      localStorage.setItem("user", JSON.stringify(demoUser));
    } catch {
      // ignore
    }
    setUser(demoUser);
    setUserName(demoUser.name || "Demo Commuter");
    setIsLoading(false);
  }, [router]);

  const logout = useCallback(() => {
    if (typeof window !== "undefined") {
      try {
        localStorage.removeItem("user");
      } catch {
        // ignore
      }
      router.push("/login");
    }
  }, [router]);

  return {
    user,
    userName,
    isLoading,
    logout,
  };
}
