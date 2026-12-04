
const API_BASE_URL = 'http://127.0.0.1:8001'

// Check backend and ML model status
export const checkBackend = async () => {
  const response = await fetch(`${API_BASE_URL}/api/health`)

  if (!response.ok) {
    throw new Error('Backend connection failed')
  }

  return await response.json()
}

// Get all available hospitals
export const getHospitals = async () => {
  const response = await fetch(`${API_BASE_URL}/api/hospitals`)

  if (!response.ok) {
    throw new Error('Unable to load hospitals')
  }

  return await response.json()
}

// Get latest historical record for a hospital
export const getLatestHospitalRecord = async (facilityId) => {
  const response = await fetch(
    `${API_BASE_URL}/api/hospitals/${facilityId}/latest`
  )

  if (!response.ok) {
    throw new Error('Unable to load latest hospital record')
  }

  return await response.json()
}

// Get historical occupancy records for a hospital
export const getHospitalHistory = async (facilityId, limit = 168) => {
  const response = await fetch(
    `${API_BASE_URL}/api/hospitals/${facilityId}/history?limit=${limit}`
  )

  if (!response.ok) {
    throw new Error('Unable to load hospital history')
  }

  return await response.json()
}

// Send hospital data to the XGBoost prediction API
export const predictOverload = async (hospitalData) => {
  const response = await fetch(`${API_BASE_URL}/api/predict`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Accept': 'application/json'
    },
    body: JSON.stringify(hospitalData)
  })

  if (!response.ok) {
    const errorData = await response.json()
    throw new Error(
      errorData.detail || 'AI prediction request failed'
    )
  }

  return await response.json()
}
