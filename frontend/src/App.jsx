
import { useState, useEffect, useMemo } from 'react'
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer
} from 'recharts'

import {
  checkBackend,
  predictOverload,
  getHospitals,
  getLatestHospitalRecord,
  getHospitalHistory
} from './api'

import './App.css'

const pages = [
  'Dashboard',
  'Hospital Monitoring',
  'AI Predictions',
  'Alert Management',
  'Reports',
  'Settings'
]

const emptyPredictionInput = {
  facility_id: '',
  civ_fonct: '',
  civ_occ: '',
  occ_pct: '',
  p24h: '',
  p48h: '',
  present: '',
  waiting: '',
  dms_amb_min: '',
  dms_civ_min: '',
  hour: '',
  day_of_week: ''
}

const formatTimestamp = (timestamp) => {
  if (!timestamp) return '—'

  return timestamp.replace('T', ' ').slice(0, 16)
}

const getCapacityStatus = (occupancy) => {
  if (!Number.isFinite(Number(occupancy))) return 'UNKNOWN'
  if (Number(occupancy) >= 100) return 'RED'
  if (Number(occupancy) >= 75) return 'YELLOW'
  return 'GREEN'
}

const formatNumber = (value, decimals = 1) => {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return '—'
  }

  return Number(value).toFixed(decimals).replace(/\.0$/, '')
}

function App() {
  const [activePage, setActivePage] = useState('Dashboard')

  // Backend and system status
  const [backendStatus, setBackendStatus] = useState('Checking...')
  const [backendMessage, setBackendMessage] = useState('')
  const [modelStatus, setModelStatus] = useState('Checking...')
  const [datasetStatus, setDatasetStatus] = useState('Checking...')

  // Hospital list
  const [hospitalIds, setHospitalIds] = useState([])
  const [hospitalListLoading, setHospitalListLoading] = useState(true)
  const [hospitalListError, setHospitalListError] = useState('')

  // Shared hospital selection for Dashboard, Monitoring and Reports
  const [selectedFacilityId, setSelectedFacilityId] = useState('')

  // Historical hospital data
  const [history, setHistory] = useState([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historyError, setHistoryError] = useState('')

  // AI prediction
  const [predictionInput, setPredictionInput] = useState(emptyPredictionInput)
  const [predictionResult, setPredictionResult] = useState(null)
  const [predictionLoading, setPredictionLoading] = useState(false)
  const [predictionError, setPredictionError] = useState('')
  const [recordTimestamp, setRecordTimestamp] = useState('')
  const [recordLoaded, setRecordLoaded] = useState(false)

  // Load backend status
  useEffect(() => {
    let active = true

    const loadBackendStatus = async () => {
      try {
        const data = await checkBackend()

        if (!active) return

        setBackendStatus(data.backend_status || 'Online')
        setBackendMessage(data.message || 'Backend connected successfully')
        setModelStatus(data.model_status || 'Unknown')
        setDatasetStatus(data.dataset_status || 'Unknown')
      } catch (error) {
        if (!active) return

        console.error('Backend connection error:', error)
        setBackendStatus('Offline')
        setBackendMessage(error.message || 'Cannot connect to backend')
        setModelStatus('Unavailable')
        setDatasetStatus('Unavailable')
      }
    }

    loadBackendStatus()

    return () => {
      active = false
    }
  }, [])

  // Load available hospitals
  useEffect(() => {
    let active = true

    const loadHospitals = async () => {
      setHospitalListLoading(true)
      setHospitalListError('')

      try {
        const data = await getHospitals()

        if (!active) return

        const ids = (data.hospitals || []).map(Number)
        setHospitalIds(ids)

        if (ids.length > 0) {
          setSelectedFacilityId(previous =>
            previous && ids.includes(Number(previous))
              ? previous
              : String(ids[0])
          )
        }
      } catch (error) {
        if (!active) return

        console.error('Hospital list error:', error)
        setHospitalListError(error.message || 'Unable to load hospitals')
      } finally {
        if (active) setHospitalListLoading(false)
      }
    }

    loadHospitals()

    return () => {
      active = false
    }
  }, [])

  // Load historical records whenever selected hospital changes
  useEffect(() => {
    if (!selectedFacilityId) {
      setHistory([])
      return
    }

    let active = true

    const loadHistory = async () => {
      setHistoryLoading(true)
      setHistoryError('')
      setHistory([])

      try {
        const data = await getHospitalHistory(selectedFacilityId, 168)

        if (!active) return

        const records = (data.history || []).map(record => ({
          ...record,
          chartTime: record.timestamp
            ? record.timestamp.replace('T', ' ').slice(5, 16)
            : '',
          occupancy: Number(record.occupancy_percentage),
          waiting: Number(record.patients_waiting),
          present: Number(record.patients_present),
          occupiedStretchers: Number(record.occupied_stretchers),
          functionalCapacity: Number(record.functional_capacity)
        }))

        setHistory(records)
      } catch (error) {
        if (!active) return

        console.error('Historical data error:', error)
        setHistoryError(error.message || 'Unable to load historical records')
      } finally {
        if (active) setHistoryLoading(false)
      }
    }

    loadHistory()

    return () => {
      active = false
    }
  }, [selectedFacilityId])

  // Keep only records with valid occupancy and waiting values
  const validHistory = useMemo(() => {
    return history.filter(record =>
      Number.isFinite(record.occupancy) &&
      Number.isFinite(record.waiting)
    )
  }, [history])

  // Latest historical record
  const latestRecord = validHistory.length > 0
    ? validHistory[validHistory.length - 1]
    : null

  // Historical analytics
  const analytics = useMemo(() => {
    if (validHistory.length === 0) {
      return {
        averageOccupancy: null,
        maximumOccupancy: null,
        averageWaiting: null,
        overloadRecords: 0,
        totalRecords: 0
      }
    }

    const occupancyValues = validHistory.map(record => record.occupancy)
    const waitingValues = validHistory.map(record => record.waiting)

    return {
      averageOccupancy:
        occupancyValues.reduce((sum, value) => sum + value, 0) /
        occupancyValues.length,

      maximumOccupancy: Math.max(...occupancyValues),

      averageWaiting:
        waitingValues.reduce((sum, value) => sum + value, 0) /
        waitingValues.length,

      overloadRecords: occupancyValues.filter(value => value >= 100).length,

      totalRecords: validHistory.length
    }
  }, [validHistory])

  const latestOccupancy = latestRecord?.occupancy ?? null
  const latestWaiting = latestRecord?.waiting ?? null
  const latestPresent = latestRecord?.present ?? null
  const latestOccupiedStretchers = latestRecord?.occupiedStretchers ?? null
  const latestFunctionalCapacity = latestRecord?.functionalCapacity ?? null

  const historicalStatus = getCapacityStatus(latestOccupancy)

  // Hospital selection
  const handleHospitalChange = (event) => {
    setSelectedFacilityId(event.target.value)
  }

  // Load latest historical record into AI prediction form
  const loadHospitalRecord = async () => {
    if (!selectedFacilityId) {
      setPredictionError('Please select a hospital first.')
      return
    }

    setPredictionLoading(true)
    setPredictionError('')
    setPredictionResult(null)
    setRecordTimestamp('')
    setRecordLoaded(false)

    try {
      const record = await getLatestHospitalRecord(selectedFacilityId)

      setPredictionInput({
        facility_id: record.facility_id,
        civ_fonct: record.civ_fonct,
        civ_occ: record.civ_occ,
        occ_pct: record.occ_pct,
        p24h: record.p24h,
        p48h: record.p48h,
        present: record.present,
        waiting: record.waiting,
        dms_amb_min: record.dms_amb_min,
        dms_civ_min: record.dms_civ_min,
        hour: record.hour,
        day_of_week: record.day_of_week
      })

      setRecordTimestamp(record.timestamp)
      setRecordLoaded(true)
    } catch (error) {
      console.error('Latest record error:', error)
      setPredictionError(error.message || 'Unable to load hospital record')
    } finally {
      setPredictionLoading(false)
    }
  }

  // Update prediction form
  const updatePredictionInput = (event) => {
    const { name, value } = event.target

    setPredictionInput(previous => ({
      ...previous,
      [name]: value
    }))

    setPredictionResult(null)
    setPredictionError('')
  }

  // Run trained XGBoost prediction
  const handlePrediction = async (event) => {
    event.preventDefault()

    if (backendStatus !== 'Online') {
      setPredictionError('Backend is offline. Start the backend before predicting.')
      return
    }

    const requiredFields = Object.keys(emptyPredictionInput)

    const missingField = requiredFields.find(field =>
      predictionInput[field] === '' ||
      predictionInput[field] === null ||
      predictionInput[field] === undefined
    )

    if (missingField) {
      setPredictionError(`Please enter a value for ${missingField}.`)
      return
    }

    setPredictionLoading(true)
    setPredictionError('')
    setPredictionResult(null)

    try {
      const inputData = {
        facility_id: Number(predictionInput.facility_id),
        civ_fonct: Number(predictionInput.civ_fonct),
        civ_occ: Number(predictionInput.civ_occ),
        occ_pct: Number(predictionInput.occ_pct),
        p24h: Number(predictionInput.p24h),
        p48h: Number(predictionInput.p48h),
        present: Number(predictionInput.present),
        waiting: Number(predictionInput.waiting),
        dms_amb_min: Number(predictionInput.dms_amb_min),
        dms_civ_min: Number(predictionInput.dms_civ_min),
        hour: Number(predictionInput.hour),
        day_of_week: Number(predictionInput.day_of_week)
      }

      const result = await predictOverload(inputData)
      setPredictionResult(result)
    } catch (error) {
      console.error('Prediction error:', error)
      setPredictionError(error.message || 'Prediction failed')
    } finally {
      setPredictionLoading(false)
    }
  }

  // Reset prediction form
  const resetPrediction = () => {
    setPredictionInput(emptyPredictionInput)
    setPredictionResult(null)
    setPredictionError('')
    setRecordTimestamp('')
    setRecordLoaded(false)
  }

  // Shared hospital selector
  const renderHospitalSelector = () => (
    <div className="capacity-edit-row">
      <div>
        <label htmlFor="shared-hospital-selector">
          Select Hospital Facility ID
        </label>

        <select
          id="shared-hospital-selector"
          value={selectedFacilityId}
          onChange={handleHospitalChange}
          disabled={hospitalListLoading || hospitalIds.length === 0}
        >
          {hospitalListLoading && (
            <option value="">Loading hospitals...</option>
          )}

          {!hospitalListLoading && hospitalIds.length === 0 && (
            <option value="">No hospitals available</option>
          )}

          {hospitalIds.map(id => (
            <option key={id} value={String(id)}>
              {id}
            </option>
          ))}
        </select>
      </div>

      <div>
        <label>Available Hospitals</label>
        <input
          type="text"
          value={
            hospitalListLoading
              ? 'Loading...'
              : `${hospitalIds.length} hospitals`
          }
          readOnly
        />
      </div>
    </div>
  )

  // Historical chart
  const renderOccupancyChart = () => (
    <div className="chart-container">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={validHistory}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis
            dataKey="chartTime"
            interval="preserveStartEnd"
            minTickGap={35}
          />
          <YAxis
            domain={['auto', 'auto']}
            label={{
              value: 'Occupancy (%)',
              angle: -90,
              position: 'insideLeft'
            }}
          />
          <Tooltip
            labelFormatter={label => `Date and time: ${label}`}
            formatter={value => [`${value}%`, 'Occupancy']}
          />
          <Line
            type="monotone"
            dataKey="occupancy"
            name="Occupancy"
            stroke="#2563eb"
            strokeWidth={2}
            dot={false}
            activeDot={{ r: 5 }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )

  // Historical waiting chart
  const renderWaitingChart = () => (
    <div className="chart-container">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={validHistory}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis
            dataKey="chartTime"
            interval="preserveStartEnd"
            minTickGap={35}
          />
          <YAxis
            domain={['auto', 'auto']}
            label={{
              value: 'Patients Waiting',
              angle: -90,
              position: 'insideLeft'
            }}
          />
          <Tooltip
            labelFormatter={label => `Date and time: ${label}`}
            formatter={value => [value, 'Patients Waiting']}
          />
          <Line
            type="monotone"
            dataKey="waiting"
            name="Patients Waiting"
            stroke="#d97706"
            strokeWidth={2}
            dot={false}
            activeDot={{ r: 5 }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )

  // Reusable historical data state
  const renderHistoryState = () => {
    if (historyLoading) {
      return <p>Loading historical hospital data...</p>
    }

    if (historyError) {
      return (
        <div className="capacity-alert red">
          <strong>Historical Data Error</strong>
          <p>{historyError}</p>
        </div>
      )
    }

    if (validHistory.length === 0) {
      return <p>No historical records are available for this hospital.</p>
    }

    return null
  }

  // Dashboard
  const renderDashboard = () => (
    <>
      <section className="dashboard-card">
        <div className="patient-heading">
          <div>
            <h2>Hospital Overview</h2>
            <p>Historical emergency department indicators</p>
          </div>
          <span className="warning-text">
            {backendStatus === 'Online' ? 'BACKEND ONLINE' : 'BACKEND OFFLINE'}
          </span>
        </div>

        {renderHospitalSelector()}

        {hospitalListError && (
          <div className="capacity-alert red">
            <strong>Hospital List Error</strong>
            <p>{hospitalListError}</p>
          </div>
        )}
      </section>

      <section className="stats-grid">
        <div className="stat-card">
          <p>Patients Present</p>
          <h2>{historyLoading ? '...' : formatNumber(latestPresent, 0)}</h2>
          <span>Latest historical record</span>
        </div>

        <div className="stat-card">
          <p>Patients Waiting</p>
          <h2>{historyLoading ? '...' : formatNumber(latestWaiting, 0)}</h2>
          <span>Latest historical record</span>
        </div>

        <div className="stat-card">
          <p>Occupied Stretchers</p>
          <h2>{historyLoading ? '...' : formatNumber(latestOccupiedStretchers, 0)}</h2>
          <span>Recorded occupied stretchers</span>
        </div>

        <div className="stat-card">
          <p>Functional Capacity</p>
          <h2>{historyLoading ? '...' : formatNumber(latestFunctionalCapacity, 0)}</h2>
          <span>Recorded functional capacity</span>
        </div>
      </section>

      <section className="content-grid">
        <div className="dashboard-card">
          <h2>Emergency Department Occupancy</h2>
          <p>Latest historical occupancy percentage</p>

          <div className="progress-container">
            <div
              className="progress-bar"
              style={{
                width: `${
                  latestOccupancy === null
                    ? 0
                    : Math.min(100, Math.max(0, latestOccupancy))
                }%`
              }}
            />
          </div>

          <h3>
            {historyLoading
              ? 'Loading...'
              : latestOccupancy === null
                ? '—'
                : `${formatNumber(latestOccupancy)}% Occupied`}
          </h3>

          <span className="warning-text">
            {historicalStatus} historical capacity status
          </span>

          <p>
            Occupancy can exceed 100% of functional capacity.
          </p>

          {latestRecord?.timestamp && (
            <p>Latest record: {formatTimestamp(latestRecord.timestamp)}</p>
          )}
        </div>

        <div className="dashboard-card">
          <h2>Historical Operational Status</h2>
          <p>Based on the selected hospital's latest available record</p>

          <div className={`capacity-alert ${historicalStatus.toLowerCase()}`}>
            <strong>
              {historicalStatus === 'RED'
                ? 'RED - Critical Occupancy'
                : historicalStatus === 'YELLOW'
                  ? 'YELLOW - Elevated Occupancy'
                  : historicalStatus === 'GREEN'
                    ? 'GREEN - Normal Occupancy'
                    : 'Data unavailable'}
            </strong>

            <p>
              {historicalStatus === 'RED'
                ? 'Recorded occupancy is at or above functional capacity.'
                : historicalStatus === 'YELLOW'
                  ? 'Recorded occupancy is elevated and requires monitoring.'
                  : historicalStatus === 'GREEN'
                    ? 'Recorded occupancy is below the warning threshold.'
                    : 'No valid historical occupancy record is available.'}
            </p>
          </div>
        </div>
      </section>

      <section className="dashboard-card chart-card">
        <h2>Historical Occupancy Trend</h2>
        <p>Hourly emergency department occupancy for the selected hospital</p>

        {renderHistoryState()}

        {!historyLoading && !historyError && validHistory.length > 0 && (
          <>
            <div className="capacity-grid">
              <div className="capacity-item">
                <span>Average Occupancy</span>
                <strong>{formatNumber(analytics.averageOccupancy)}%</strong>
              </div>

              <div className="capacity-item">
                <span>Average Waiting</span>
                <strong>{formatNumber(analytics.averageWaiting)}</strong>
              </div>

              <div className="capacity-item">
                <span>Records at or Above 100%</span>
                <strong>{analytics.overloadRecords}</strong>
              </div>

              <div className="capacity-item">
                <span>Records Analysed</span>
                <strong>{analytics.totalRecords}</strong>
              </div>
            </div>

            {renderOccupancyChart()}
          </>
        )}

        <div className="capacity-alert yellow">
          <strong>Historical Data Notice</strong>
          <p>
            These indicators are calculated from historical emergency
            department records. They are not live hospital measurements.
            The dataset does not contain individual patient triage priorities
            or verified bed inventory.
          </p>
        </div>
      </section>
    </>
  )

  // Hospital Monitoring
  const renderMonitoring = () => (
    <>
      <section className="dashboard-card">
        <h2>Hospital Monitoring</h2>
        <p>
          Monitor historical emergency department capacity and patient
          indicators for available hospital facilities.
        </p>

        {renderHospitalSelector()}

        {hospitalListError && (
          <div className="capacity-alert red">
            <strong>Hospital List Error</strong>
            <p>{hospitalListError}</p>
          </div>
        )}
      </section>

      <section className="stats-grid">
        <div className="stat-card">
          <p>Occupancy</p>
          <h2>{historyLoading ? '...' : latestOccupancy === null ? '—' : `${formatNumber(latestOccupancy)}%`}</h2>
          <span>Latest historical value</span>
        </div>

        <div className="stat-card">
          <p>Patients Present</p>
          <h2>{historyLoading ? '...' : formatNumber(latestPresent, 0)}</h2>
          <span>Latest historical value</span>
        </div>

        <div className="stat-card">
          <p>Patients Waiting</p>
          <h2>{historyLoading ? '...' : formatNumber(latestWaiting, 0)}</h2>
          <span>Latest historical value</span>
        </div>

        <div className="stat-card">
          <p>Functional Capacity</p>
          <h2>{historyLoading ? '...' : formatNumber(latestFunctionalCapacity, 0)}</h2>
          <span>Recorded functional capacity</span>
        </div>
      </section>

      <section className="dashboard-card">
        <h2>Hospital Operational Details</h2>

        {renderHistoryState()}

        {!historyLoading && !historyError && latestRecord && (
          <>
            <div className="capacity-grid">
              <div className="capacity-item">
                <span>Facility ID</span>
                <strong>{selectedFacilityId}</strong>
              </div>

              <div className="capacity-item">
                <span>Occupied Stretchers</span>
                <strong>{formatNumber(latestOccupiedStretchers, 0)}</strong>
              </div>

              <div className="capacity-item">
                <span>Functional Capacity</span>
                <strong>{formatNumber(latestFunctionalCapacity, 0)}</strong>
              </div>

              <div className="capacity-item">
                <span>Occupancy Status</span>
                <strong>{historicalStatus}</strong>
              </div>
            </div>

            <p>
              Latest available record: {formatTimestamp(latestRecord.timestamp)}
            </p>

            <div className={`capacity-alert ${historicalStatus.toLowerCase()}`}>
              <strong>{historicalStatus} Capacity Status</strong>
              <p>
                {historicalStatus === 'RED'
                  ? 'Historical occupancy is at or above 100% of functional capacity.'
                  : historicalStatus === 'YELLOW'
                    ? 'Historical occupancy is elevated.'
                    : 'Historical occupancy is below the warning threshold.'}
              </p>
            </div>
          </>
        )}
      </section>

      <section className="dashboard-card chart-card">
        <h2>Occupancy History</h2>
        <p>Historical occupancy trend for the selected facility</p>

        {renderHistoryState()}

        {!historyLoading && !historyError && validHistory.length > 0 &&
          renderOccupancyChart()}
      </section>

      <section className="dashboard-card chart-card">
        <h2>Waiting Patients History</h2>
        <p>Historical waiting patient count for the selected facility</p>

        {renderHistoryState()}

        {!historyLoading && !historyError && validHistory.length > 0 &&
          renderWaitingChart()}
      </section>

      <div className="capacity-alert yellow">
        <strong>Data Limitation</strong>
        <p>
          This page displays recorded emergency department indicators.
          It does not represent live monitoring, actual available beds,
          staffing levels, or individual patient information.
        </p>
      </div>
    </>
  )

  // AI prediction input field
  const renderPredictionField = (name, label, type = 'number', options = {}) => (
    <div>
      <label htmlFor={`prediction-${name}`}>{label}</label>

      {options.select ? (
        <select
          id={`prediction-${name}`}
          name={name}
          value={predictionInput[name]}
          onChange={updatePredictionInput}
          required
        >
          {options.select.map(option => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      ) : (
        <input
          id={`prediction-${name}`}
          name={name}
          type={type}
          min={options.min ?? (type === 'number' ? 0 : undefined)}
          max={options.max}
          step={options.step || 'any'}
          value={predictionInput[name]}
          onChange={updatePredictionInput}
          required
        />
      )}
    </div>
  )

  // AI Predictions
  const renderPredictions = () => (
    <>
      <section className="dashboard-card prediction-section">
        <div className="patient-heading">
          <div>
            <h2>AI-Based Hospital Overload Prediction</h2>
            <p>
              Predict emergency department overload using the trained XGBoost model.
            </p>
          </div>

          <span className="warning-text">
            {backendStatus === 'Online' ? 'BACKEND ONLINE' : 'BACKEND OFFLINE'}
          </span>
        </div>

        <div className="capacity-grid">
          <div className="capacity-item">
            <span>AI Model</span>
            <strong>{backendStatus === 'Online' ? 'Connected' : 'Unavailable'}</strong>
          </div>

          <div className="capacity-item">
            <span>Model Type</span>
            <strong>XGBoost</strong>
          </div>

          <div className="capacity-item">
            <span>Prediction Task</span>
            <strong>Overload Detection</strong>
          </div>

          <div className="capacity-item">
            <span>Prediction Horizon</span>
            <strong>Next 2 Hours</strong>
          </div>
        </div>
      </section>

      <section className="dashboard-card">
        <h2>1. Select Hospital</h2>
        <p>
          Load the latest available historical record for a hospital facility.
        </p>

        {renderHospitalSelector()}

        <div className="action-buttons">
          <button
            type="button"
            className="primary-button"
            onClick={loadHospitalRecord}
            disabled={
              predictionLoading ||
              hospitalListLoading ||
              !selectedFacilityId ||
              backendStatus !== 'Online'
            }
          >
            {predictionLoading ? 'Loading...' : 'Load Latest Hospital Data'}
          </button>
        </div>

        {recordLoaded && (
          <div className="capacity-alert green">
            <strong>Historical Record Loaded</strong>
            <p>Facility ID: {predictionInput.facility_id}</p>
            <p>Record timestamp: {formatTimestamp(recordTimestamp)}</p>
            <p>You can review or edit the values before prediction.</p>
          </div>
        )}

        {predictionError && (
          <div className="capacity-alert red">
            <strong>Prediction Error</strong>
            <p>{predictionError}</p>
          </div>
        )}
      </section>

      <section className="dashboard-card">
        <h2>2. Hospital Operational Data</h2>
        <p>
          Use the loaded historical values or enter operational values manually.
        </p>

        <form className="patient-form" onSubmit={handlePrediction}>
          <div className="capacity-edit-row">
            {renderPredictionField('facility_id', 'Hospital Facility ID')}
            {renderPredictionField('civ_fonct', 'Functional Capacity')}
            {renderPredictionField('civ_occ', 'Occupied Stretchers')}
            {renderPredictionField('occ_pct', 'Occupancy Percentage')}
            {renderPredictionField('p24h', 'Patients in Last 24 Hours')}
            {renderPredictionField('p48h', 'Patients in Last 48 Hours')}
            {renderPredictionField('present', 'Patients Present')}
            {renderPredictionField('waiting', 'Patients Waiting')}
            {renderPredictionField('dms_amb_min', 'Average Ambulance Wait (Minutes)')}
            {renderPredictionField('dms_civ_min', 'Average Civilian Wait (Minutes)')}
            {renderPredictionField('hour', 'Hour of Day (0–23)', 'number', {
              min: 0,
              max: 23
            })}

            {renderPredictionField('day_of_week', 'Day of Week', 'number', {
              select: [
                { value: 0, label: 'Monday' },
                { value: 1, label: 'Tuesday' },
                { value: 2, label: 'Wednesday' },
                { value: 3, label: 'Thursday' },
                { value: 4, label: 'Friday' },
                { value: 5, label: 'Saturday' },
                { value: 6, label: 'Sunday' }
              ]
            })}
          </div>

          <div className="action-buttons">
            <button
              type="submit"
              className="primary-button"
              disabled={predictionLoading || backendStatus !== 'Online'}
            >
              {predictionLoading ? 'Predicting...' : 'Predict Overload'}
            </button>

            <button
              type="button"
              className="delete-button"
              onClick={resetPrediction}
              disabled={predictionLoading}
            >
              Reset
            </button>
          </div>
        </form>
      </section>

      {predictionResult && (
        <section className="dashboard-card">
          <h2>3. AI Prediction Result</h2>

          <div className={`capacity-alert ${(predictionResult.alert_level || 'yellow').toLowerCase()}`}>
            <strong>
              {predictionResult.alert_level} - {predictionResult.overload_prediction}
            </strong>
            <p>The trained XGBoost model completed the prediction.</p>
          </div>

          <div className="capacity-grid">
            <div className="capacity-item">
              <span>Hospital ID</span>
              <strong>{predictionResult.hospital_id}</strong>
            </div>

            <div className="capacity-item">
              <span>Current Occupancy</span>
              <strong>{predictionResult.occupancy_percentage}%</strong>
            </div>

            <div className="capacity-item">
              <span>Overload Probability</span>
              <strong>{predictionResult.overload_probability}%</strong>
            </div>

            <div className="capacity-item">
              <span>Predicted Class</span>
              <strong>{predictionResult.predicted_class}</strong>
            </div>
          </div>

          <h3>Overload Probability</h3>

          <div className="progress-container large-progress">
            <div
              className="progress-bar"
              style={{
                width: `${Math.min(
                  100,
                  Math.max(0, Number(predictionResult.overload_probability) || 0)
                )}%`
              }}
            />
          </div>

          <p>
            Estimated overload probability: {predictionResult.overload_probability}%
          </p>

          <p><strong>Model status:</strong> {predictionResult.model_status}</p>
          <p><strong>Data type:</strong> {predictionResult.data_type}</p>
        </section>
      )}

      <div className="capacity-alert yellow">
        <strong>Decision Support Notice</strong>
        <p>
          Predictions are generated from historical or user-provided hospital
          operational data. This prototype is not connected to live hospital
          systems. Model outputs must not replace clinical judgment or
          emergency triage procedures.
        </p>
      </div>
    </>
  )

  // Alert Management
  const renderAlerts = () => {
    const hasHistoricalAlert = latestOccupancy !== null
    const hasPredictionAlert = predictionResult !== null

    return (
      <>
        <section className="dashboard-card">
          <h2>Alert Management</h2>
          <p>
            Operational indicators based on historical occupancy and actual
            AI prediction results.
          </p>

          {renderHospitalSelector()}
        </section>

        <section className="dashboard-card">
          <h3>Historical Hospital Occupancy Alert</h3>

          {historyLoading ? (
            <p>Loading hospital status...</p>
          ) : historyError ? (
            <div className="capacity-alert red">
              <strong>Unable to retrieve historical status</strong>
              <p>{historyError}</p>
            </div>
          ) : !hasHistoricalAlert ? (
            <p>No historical occupancy alert is available.</p>
          ) : (
            <div className={`capacity-alert ${historicalStatus.toLowerCase()}`}>
              <strong>
                {historicalStatus} - Historical Occupancy Status
              </strong>

              <p>Facility ID: {selectedFacilityId}</p>
              <p>Latest occupancy: {formatNumber(latestOccupancy)}%</p>
              <p>Patients waiting: {formatNumber(latestWaiting, 0)}</p>
              <p>
                Record timestamp: {formatTimestamp(latestRecord?.timestamp)}
              </p>

              <p>
                {historicalStatus === 'RED'
                  ? 'Recorded occupancy is at or above 100% of functional capacity.'
                  : historicalStatus === 'YELLOW'
                    ? 'Recorded occupancy is elevated and requires monitoring.'
                    : 'Recorded occupancy is below the warning threshold.'}
              </p>
            </div>
          )}
        </section>

        <section className="dashboard-card">
          <h3>AI Prediction Alert</h3>

          {!hasPredictionAlert ? (
            <p>
              No AI prediction alert is available yet. Run a prediction from
              the AI Predictions page to display its result here.
            </p>
          ) : (
            <div className={`capacity-alert ${(predictionResult.alert_level || 'yellow').toLowerCase()}`}>
              <strong>
                {predictionResult.alert_level} - {predictionResult.overload_prediction}
              </strong>

              <p>Hospital ID: {predictionResult.hospital_id}</p>
              <p>Overload probability: {predictionResult.overload_probability}%</p>
              <p>Occupancy: {predictionResult.occupancy_percentage}%</p>
              <p>Model: XGBoost</p>
            </div>
          )}
        </section>

        <div className="capacity-alert yellow">
          <strong>Alert Interpretation</strong>
          <p>
            RED indicates occupancy at or above 100% or a high model probability.
            YELLOW indicates elevated occupancy or model probability.
            GREEN indicates values below the configured warning thresholds.
            These are prototype decision-support indicators, not clinical alerts.
          </p>
        </div>
      </>
    )
  }

  // Reports
  const renderReports = () => (
    <>
      <section className="dashboard-card">
        <div className="patient-heading">
          <div>
            <h2>Reports and Analytics</h2>
            <p>
              Historical emergency department analytics for the selected facility.
            </p>
          </div>
        </div>

        {renderHospitalSelector()}

        {renderHistoryState()}

        {!historyLoading && !historyError && validHistory.length > 0 && (
          <>
            <h3>Historical Hospital Summary</h3>

            <p>Facility ID: <strong>{selectedFacilityId}</strong></p>
            <p>
              Latest record:{' '}
              <strong>{formatTimestamp(latestRecord?.timestamp)}</strong>
            </p>

            <div className="capacity-grid">
              <div className="capacity-item">
                <span>Latest Patients Present</span>
                <strong>{formatNumber(latestPresent, 0)}</strong>
              </div>

              <div className="capacity-item">
                <span>Latest Patients Waiting</span>
                <strong>{formatNumber(latestWaiting, 0)}</strong>
              </div>

              <div className="capacity-item">
                <span>Latest Occupancy</span>
                <strong>{formatNumber(latestOccupancy)}%</strong>
              </div>

              <div className="capacity-item">
                <span>Average Occupancy</span>
                <strong>{formatNumber(analytics.averageOccupancy)}%</strong>
              </div>

              <div className="capacity-item">
                <span>Maximum Occupancy</span>
                <strong>{formatNumber(analytics.maximumOccupancy)}%</strong>
              </div>

              <div className="capacity-item">
                <span>Average Patients Waiting</span>
                <strong>{formatNumber(analytics.averageWaiting)}</strong>
              </div>

              <div className="capacity-item">
                <span>Records at or Above 100%</span>
                <strong>{analytics.overloadRecords}</strong>
              </div>

              <div className="capacity-item">
                <span>Total Records Analysed</span>
                <strong>{analytics.totalRecords}</strong>
              </div>
            </div>
          </>
        )}
      </section>

      {!historyLoading && !historyError && validHistory.length > 0 && (
        <>
          <section className="dashboard-card chart-card">
            <h2>Historical Occupancy Trend</h2>
            <p>Hourly emergency department occupancy</p>
            {renderOccupancyChart()}
          </section>

          <section className="dashboard-card chart-card">
            <h2>Historical Waiting Patients Trend</h2>
            <p>Hourly waiting patient count</p>
            {renderWaitingChart()}
          </section>
        </>
      )}

      <div className="capacity-alert yellow">
        <strong>Historical Data Notice</strong>
        <p>
          All reports are calculated from historical hospital records returned
          by the backend. They are not live measurements. Occupancy values
          above 100% are retained because emergency department occupancy can
          exceed recorded functional capacity.
        </p>
      </div>
    </>
  )

  // Settings
  const renderSettings = () => (
    <section className="dashboard-card">
      <h2>System Settings and Information</h2>
      <p>Application configuration and component availability.</p>

      <div className="settings-item">
        <span>Application Name</span>
        <strong>Vanguard Triage</strong>
      </div>

      <div className="settings-item">
        <span>Application Type</span>
        <strong>Hospital Decision Support Prototype</strong>
      </div>

      <div className="settings-item">
        <span>Frontend</span>
        <strong>React and Vite</strong>
      </div>

      <div className="settings-item">
        <span>Backend Framework</span>
        <strong>Python FastAPI</strong>
      </div>

      <div className="settings-item">
        <span>Backend Status</span>
        <strong>{backendStatus}</strong>
      </div>

      <div className="settings-item">
        <span>Backend Message</span>
        <strong>{backendMessage || 'Waiting for connection...'}</strong>
      </div>

      <div className="settings-item">
        <span>Machine Learning Model</span>
        <strong>{modelStatus}</strong>
      </div>

      <div className="settings-item">
        <span>Historical Dataset</span>
        <strong>{datasetStatus}</strong>
      </div>

      <div className="settings-item">
        <span>Available Hospital Facilities</span>
        <strong>{hospitalIds.length}</strong>
      </div>

      <div className="settings-item">
        <span>Selected Facility</span>
        <strong>{selectedFacilityId || 'None'}</strong>
      </div>

      <div className="settings-item">
        <span>Prediction Model</span>
        <strong>XGBoost</strong>
      </div>

      <div className="settings-item">
        <span>Prediction Horizon</span>
        <strong>Next 2 Hours</strong>
      </div>

      <div className="capacity-alert yellow">
        <strong>Prototype Scope</strong>
        <p>
          Vanguard Triage uses historical emergency department operational
          records and a trained machine learning model. It does not currently
          connect to live hospital information systems, patient records,
          staffing systems, or verified bed inventory.
        </p>
      </div>
    </section>
  )

  // Page selection
  const renderPage = () => {
    switch (activePage) {
      case 'Dashboard':
        return renderDashboard()

      case 'Hospital Monitoring':
        return renderMonitoring()

      case 'AI Predictions':
        return renderPredictions()

      case 'Alert Management':
        return renderAlerts()

      case 'Reports':
        return renderReports()

      case 'Settings':
        return renderSettings()

      default:
        return renderDashboard()
    }
  }

  return (
    <div className="app">
      <aside className="sidebar">
        <div>
          <h2>Vanguard Triage</h2>
          <p className="sidebar-subtitle">Hospital Decision Support</p>
        </div>

        <nav>
          {pages.map(page => (
            <button
              key={page}
              className={activePage === page ? 'nav-link active' : 'nav-link'}
              onClick={() => setActivePage(page)}
            >
              {page}
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          Emergency Department
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <h1>
              {activePage === 'Dashboard'
                ? 'Hospital Dashboard'
                : activePage}
            </h1>
            <p>Vanguard Triage | Emergency Department</p>
          </div>

          <div className="admin-profile">
            <span>Administrator</span>

            <span
              style={{
                color: backendStatus === 'Online' ? 'green' : 'red',
                fontWeight: 'bold',
                marginLeft: '12px'
              }}
            >
              Backend: {backendStatus}
            </span>

            <div className="profile-circle">A</div>
          </div>
        </header>

        {renderPage()}

        <footer>
          Vanguard Triage | Hospital Operations Decision Support System
        </footer>
      </main>
    </div>
  )
}

export default App
