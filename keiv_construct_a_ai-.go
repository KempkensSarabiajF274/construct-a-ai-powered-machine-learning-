package main

import (
	"encoding/csv"
	"fmt"
	"log"
	"os"
	"strconv"

	"github.com/sajari/regression"
)

type ModelTracker struct {
	models map[string]*regression.Regression
}

func NewModelTracker() *ModelTracker {
	return &ModelTracker{models: make(map[string]*regression.Regression)}
}

func (mt *ModelTracker) AddModel(name string, data [][]float64) error {
	r, err := regression.NewLinear(data, nil)
	if err != nil {
		return err
	}
	mt.models[name] = r
	return nil
}

func (mt *ModelTracker) TrainModel(name string, data [][]float64) error {
	model, ok := mt.models[name]
	if !ok {
		return fmt.Errorf("model %s not found", name)
	}
	return model.Train(data)
}

func (mt *ModelTracker) Predict(name string, input []float64) (float64, error) {
	model, ok := mt.models[name]
	if !ok {
		return 0, fmt.Errorf("model %s not found", name)
	}
	output, err := model.Predict(input)
	return output, err
}

func (mt *ModelTracker) LoadDataFromFile(filename string) ([][]float64, error) {
	f, err := os.Open(filename)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := csv.NewReader(f)
	record, err := r.ReadAll()
	if err != nil {
		return nil, err
	}
	data := make([][]float64, len(record))
	for i, rec := range record {
		data[i] = make([]float64, len(rec))
		for j, val := range rec {
			data[i][j], err = strconv.ParseFloat(val, 64)
			if err != nil {
				return nil, err
			}
		}
	}
	return data, nil
}

func main() {
	mt := NewModelTracker()
	data, err := mt.LoadDataFromFile("data.csv")
	if err != nil {
		log.Fatal(err)
	}
	err = mt.AddModel("linear", data)
	if err != nil {
		log.Fatal(err)
	}
	err = mt.TrainModel("linear", data)
	if err != nil {
		log.Fatal(err)
	}
	input := []float64{1, 2, 3}
	output, err := mt.Predict("linear", input)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("Predicted output: %f\n", output)
}