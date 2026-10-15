import { Route, Routes } from "react-router-dom"

import { Layout } from "@/components/Layout"
import { AblationsPage } from "@/pages/AblationsPage"
import { ArtifactsPage } from "@/pages/ArtifactsPage"
import { EsnliPage } from "@/pages/EsnliPage"
import { ExplorerPage } from "@/pages/ExplorerPage"
import { FaithfulnessPage } from "@/pages/FaithfulnessPage"
import { MethodComparisonPage } from "@/pages/MethodComparisonPage"
import { ProgressPage } from "@/pages/ProgressPage"
import { ResultsPage } from "@/pages/ResultsPage"

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<ExplorerPage />} />
        <Route path="wyniki" element={<ResultsPage />} />
        <Route path="porownanie" element={<MethodComparisonPage />} />
        <Route path="wiernosc" element={<FaithfulnessPage />} />
        <Route path="artefakty" element={<ArtifactsPage />} />
        <Route path="esnli" element={<EsnliPage />} />
        <Route path="ablacje" element={<AblationsPage />} />
        <Route path="postep" element={<ProgressPage />} />
      </Route>
    </Routes>
  )
}
