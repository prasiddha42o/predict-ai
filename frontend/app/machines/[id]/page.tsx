import { notFound } from "next/navigation";
import { MachineDetail } from "./MachineDetail";

// Thin server component: its only job is awaiting the (Next 16) async
// `params` and handing a plain number down to the client component that
// does the actual fetching/rendering. A non-numeric id is a 404 here rather
// than a request for `/machines/NaN`.
export default async function MachineDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  if (!/^\d+$/.test(id)) notFound();
  return <MachineDetail id={Number(id)} />;
}
