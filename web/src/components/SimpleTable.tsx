import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"

interface Column<Row> {
  header: string
  cell: (row: Row) => ReactNode
  numeric?: boolean
}

export function SimpleTable<Row>({ rows, columns, highlightFirstRow = false }: {
  rows: Row[]
  columns: Column<Row>[]
  highlightFirstRow?: boolean
}) {
  return (
    <Table>
      <TableHeader>
        <TableRow>
          {columns.map((column) => (
            <TableHead key={column.header} scope="col" className={column.numeric ? "text-right" : undefined}>
              {column.header}
            </TableHead>
          ))}
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((row, index) => (
          <TableRow key={index} className={highlightFirstRow && index === 0
            ? "bg-accent/70 hover:bg-accent [&>td:first-child]:border-l-2 [&>td:first-child]:border-primary [&>td:first-child]:font-semibold [&>td:first-child]:text-accent-foreground"
            : undefined}>
            {columns.map((column) => (
              <TableCell
                key={column.header}
                className={column.numeric ? "text-right tabular-nums" : undefined}
              >
                {column.cell(row)}
              </TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

import type { ReactNode } from "react"

