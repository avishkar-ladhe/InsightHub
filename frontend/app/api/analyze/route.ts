export const dynamic = "force-dynamic"

export async function GET(req: Request) {
  const { searchParams } = new URL(req.url)

  const file_id = searchParams.get("file_id")
  const state = searchParams.get("state")
  const gender = searchParams.get("gender")
  const age = searchParams.get("age")

  const params = new URLSearchParams()

  if (file_id) params.append("file_id", file_id)
  if (state) params.append("state", state)
  if (gender) params.append("gender", gender)
  if (age) params.append("age", age)

  const backendRes = await fetch(
    `http://localhost:8000/api/query?${params.toString()}`,
    { cache: "no-store" }
  )

  if (!backendRes.ok) {
    return Response.json({ error: "Backend query failed" }, { status: 500 })
  }

  const data = await backendRes.json()

  return Response.json(data)
}