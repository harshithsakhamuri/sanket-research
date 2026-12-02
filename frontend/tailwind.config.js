/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        // Brand = forest green (land), accent = saffron gold.
        brand: { 50: "#eef8f3", 100: "#d7efe5", 200: "#b0dfcb", 300: "#7cc4a6", 400: "#45a883", 500: "#24906d", 600: "#1c7358", 700: "#155a45", 800: "#0f4535", 900: "#0a3328", 950: "#06231c" },
        gold: { 50: "#fdf8ec", 100: "#f8ecd2", 200: "#f0d7a2", 300: "#e9c27a", 400: "#e6bb64", 500: "#d9a441", 600: "#b9852a", 700: "#8f6420" },
        ink: { DEFAULT: "#13201b", 2: "#4d5a54", 3: "#88928d" },
        line: "#e5e1d6",
        surface: "#f7f5ef",
      },
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', "system-ui", "Segoe UI", "sans-serif"],
        display: ["Fraunces", "Georgia", "serif"],
      },
      boxShadow: {
        card: "0 1px 2px rgba(16,40,32,0.04), 0 4px 16px -6px rgba(16,40,32,0.08)",
        lift: "0 10px 30px -10px rgba(10,51,40,0.35)",
      },
    },
  },
  plugins: [],
};
