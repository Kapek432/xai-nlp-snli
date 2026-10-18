import { useQuery } from "@tanstack/react-query"

import { api, type Feature } from "@/lib/api"

const STATIC = { staleTime: Infinity, retry: 1 } as const

export const useDatasets = () => useQuery({ queryKey: ["datasets"], queryFn: api.datasets, ...STATIC })

export const useCapabilities = () =>
  useQuery({ queryKey: ["capabilities"], queryFn: api.capabilities, ...STATIC })
export const useModels = () => useQuery({ queryKey: ["models"], queryFn: api.models, ...STATIC, staleTime: 5000 })
export const useMethods = () =>
  useQuery({ queryKey: ["methods"], queryFn: api.methods, ...STATIC })
export const useExamples = () =>
  useQuery({ queryKey: ["examples"], queryFn: api.examples, ...STATIC })
export const useMetrics = () =>
  useQuery({ queryKey: ["metrics"], queryFn: api.metrics, ...STATIC, staleTime: 5000 })
export const useFigures = () =>
  useQuery({ queryKey: ["figures"], queryFn: api.figures, ...STATIC })

export function useFeature(featureId: string): Feature | undefined {
  const { data } = useCapabilities()
  return data?.features.find((feature) => feature.id === featureId)
}
