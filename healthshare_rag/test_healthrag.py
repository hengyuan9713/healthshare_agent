import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
import sqlite3
from healthrag import init_db, read_sql, PatientTools, run_agent, query_patient, NoteIndex

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = init_db(Path(self.tmp.name)/'demo.db')
        self.tools = PatientTools(self.path,'P001')
    def tearDown(self):
        self.tmp.cleanup()
    def test_seed_and_sql(self):
        init_db(self.path)
        self.assertEqual(len(read_sql(self.path,'SELECT * FROM patients')),2)
        self.assertEqual(query_patient(self.path,'P001','latest_lab','creatinine')[0]['lab_id'],'L03')
        self.assertEqual(query_patient(self.path,'P002','latest_lab','creatinine')[0]['lab_id'],'L05')
    def test_read_only(self):
        with self.assertRaises(sqlite3.OperationalError):
            read_sql(self.path,'DELETE FROM labs')
    def test_scope_and_injection(self):
        with self.assertRaises(ValueError):
            self.tools.dispatch('query_records',{'query_name':'latest_lab','lab_test':'creatinine','patient_id':'P002'})
        self.assertEqual(query_patient(self.path,'P001','latest_lab',"x' OR 1=1 --"),[])
        self.assertEqual(NoteIndex(self.path,'P001').search('asthma'),[])
        self.assertEqual(NoteIndex(self.path,'P002').search('asthma')[0]['note_id'],'N04')
    def test_offline(self):
        r = run_agent('Latest creatinine?',self.tools)
        self.assertIn('[L03]',r['answer'])
        self.assertNotIn('[L05]',r['answer'])
        r = run_agent('Why was the patient hospitalized and what was the creatinine history?',self.tools)
        self.assertEqual({x['tool'] for x in r['trace']},{'query_records','search_notes'})
        self.assertIn('[N02]',r['answer'])
    def test_mocked_llm_loop(self):
        class MockResponses:
            def __init__(self): self.n=0
            def create(self, **kw):
                self.n+=1
                if self.n==1:
                    return NS(output=[NS(type='function_call',name='query_records',arguments='{"query_name":"latest_lab","lab_test":"creatinine"}',call_id='call1')])
                assert kw['input'][-1]['call_id']=='call1'
                assert 'L03' in kw['input'][-1]['output']
                return NS(output=[], status='completed', output_text='Latest creatinine: 1 mg/dL [L03].')
        result=run_agent('Latest creatinine?',self.tools,mode='llm',client=NS(responses=MockResponses()))
        self.assertIn('[L03]', result['answer'])

if __name__=='__main__': unittest.main()
