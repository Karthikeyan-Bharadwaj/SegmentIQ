import "./globals.css";

export const metadata = {
  title: "SegmentIQ",
  description: "Customer segmentation and probabilistic CLV",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
